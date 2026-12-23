"""Shared player classes for training, evaluation, and self-play.

Two families live here:

- Scripted opponents (`OPPONENTS`): poke-env's baselines wrapped with
  stochastic mega evolution, since the stock baselines have no mega
  logic at all and Champions is a mega format.
- `PolicyPlayer`: a Player piloted by a MaskablePPO policy network.
  Used for evaluation (play.py) and as the frozen-snapshot opponent in
  self-play training (train.py).
"""

from __future__ import annotations

import random

import numpy as np
from gymnasium.spaces import Discrete
from showdown_vgc_agent.joint_actions import decode_action, joint_mask
from poke_env.battle import DoubleBattle, Move, MoveCategory, Target
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder, DoubleBattleOrder

from showdown_vgc_agent.envs import TEAM_SIZE, VGCDoublesEnv, embed_for_policy
from showdown_vgc_agent.orders import numeric_switch_orders


class StochasticMegaMixin:
    """Make a scripted player mega evolve with probability MEGA_PROB on
    each turn where it's legal.

    poke-env's baseline players have no mega logic at all, which both
    flatters win rates in a mega format and starves the agent of practice
    against megas. Per-turn randomness (rather than always-mega) spreads
    the timing geometrically - usually turn 1-2, sometimes later, rarely
    never - so the agent can't overfit to a fixed opponent mega schedule.
    """

    MEGA_PROB = 0.6

    def choose_move(self, battle):
        order = super().choose_move(battle)
        if isinstance(battle, DoubleBattle) and isinstance(order, DoubleBattleOrder):
            # Baselines can fall back to random legal orders that already
            # include a Mega. Own the flags completely before adding ours.
            candidates = []
            for pos, sub in enumerate((order.first_order, order.second_order)):
                sub.mega = False
                if battle.can_mega_evolve[pos] and isinstance(sub.order, Move):
                    candidates.append(sub)
            if candidates and random.random() < self.MEGA_PROB:
                random.choice(candidates).mega = True
        return numeric_switch_orders(order, battle)


class MegaMaxBasePowerPlayer(StochasticMegaMixin, MaxBasePowerPlayer):
    pass


class MegaSimpleHeuristicsPlayer(StochasticMegaMixin, SimpleHeuristicsPlayer):
    pass


class SafeRandomPlayer(RandomPlayer):
    def choose_move(self, battle):
        return numeric_switch_orders(super().choose_move(battle), battle)


class DamagePlayer(Player):
    """A damage-calculator greedy player: a harder benchmark and training
    opponent than poke-env's baselines, which ignore stats, items, HP and
    Protect.

    Per slot it scores each legal (move, target) by expected damage from
    damage.py, capped at the target's remaining HP plus a knock-out bonus
    (spread moves count both foes, minus damage to its own partner). It
    avoids sending a second attack into a foe its partner already knocks
    out, uses Fake Out on a mon's first turn, Protects (with probability
    PROTECT_PROB) when a foe threatens a knock-out and it did not Protect
    last turn, and Mega Evolves at the first chance. Preview is random,
    like the other scripted players, so it measures in-battle play.
    """

    PROTECT_PROB = 0.7
    KO_BONUS = 0.5

    def __init__(self, *args, seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._rng = random.Random(seed)

    def choose_move(self, battle):
        if not isinstance(battle, DoubleBattle):
            return self.choose_random_move(battle)
        try:
            return numeric_switch_orders(self._choose(battle), battle)
        except Exception:  # never let a scoring gap forfeit a benchmark turn
            return numeric_switch_orders(self.choose_random_doubles_move(battle), battle)

    def _choose(self, battle):
        from poke_env.player.battle_order import PassBattleOrder
        from showdown_vgc_agent import damage as D

        foes = battle.opponent_active_pokemon
        orders, taken, knocked_out = [], set(), set()
        mega_used = False
        with D.filled_stats(battle):
            for pos, mon in enumerate(battle.active_pokemon):
                if battle.force_switch[pos] or (mon is None and battle.available_switches[pos]):
                    choice = self._best_switch(battle, pos, taken, D)
                    if choice is None:
                        orders.append(PassBattleOrder())
                    else:
                        taken.add(choice.species)
                        orders.append(self.create_order(choice))
                    continue
                if mon is None or not battle.available_moves[pos] or any(battle.force_switch):
                    orders.append(PassBattleOrder())
                    continue
                move, target, kos = self._best_move(battle, pos, mon, foes, knocked_out, D)
                knocked_out |= kos
                mega = battle.can_mega_evolve[pos] and not mega_used and move.category != MoveCategory.STATUS
                mega_used |= mega
                orders.append(self.create_order(move, move_target=target, mega=mega))
        return DoubleBattleOrder(orders[0], orders[1])

    def _best_move(self, battle, pos, mon, foes, knocked_out, D):
        ally = battle.active_pokemon[1 - pos]
        best, best_score = None, -1e9
        threat = max((D.ko_score(D.hit(battle, foe, mon, m), mon.current_hp_fraction)
                      for foe in foes if foe is not None and not foe.fainted
                      for m in D.threat_moves(foe)), default=0.0)
        for move in battle.available_moves[pos]:
            targets = battle.get_possible_showdown_targets(move, mon) or [0]
            for target in targets:
                score, kos = self._score(battle, mon, ally, move, target, foes, knocked_out, threat, D)
                if score > best_score:
                    best, best_score = (move, target, kos), score
        return best

    def _score(self, battle, mon, ally, move, target, foes, knocked_out, threat, D):
        if move.is_protect_move:
            if threat >= 0.5 and not mon.protect_counter and self._rng.random() < self.PROTECT_PROB:
                return 10.0, set()
            return -1.0, set()
        if move.id == "fakeout":
            if mon.first_turn and target in (1, 2) and foes[target - 1] is not None:
                h = D.hit(battle, mon, foes[target - 1], move)
                return (0.9 if h.high > 0 else -1.0), set()
            return -1.0, set()
        if move.category == MoveCategory.STATUS:
            return 0.0, set()
        accuracy = move.accuracy if isinstance(move.accuracy, float) else 1.0
        spread = move.target in (Target.ALL_ADJACENT, Target.ALL_ADJACENT_FOES)
        victims = [i for i in (0, 1) if spread or target == i + 1]
        score, kos = 0.0, set()
        for i in victims:
            foe = foes[i]
            if foe is None or foe.fainted:
                continue
            h = D.hit(battle, mon, foe, move)
            value = min(h.mean, foe.current_hp_fraction) + self.KO_BONUS * D.ko_score(h, foe.current_hp_fraction)
            if i in knocked_out:
                value *= 0.2  # partner already takes this foe
            score += value
            if D.ko_score(h, foe.current_hp_fraction) == 1.0:
                kos.add(i)
        if move.target == Target.ALL_ADJACENT and ally is not None and not ally.fainted:
            score -= 1.5 * min(D.hit(battle, mon, ally, move).mean, ally.current_hp_fraction)
        return score * accuracy, kos

    def _best_switch(self, battle, pos, taken, D):
        options = [m for m in battle.available_switches[pos] if m.species not in taken]
        foes = [f for f in battle.opponent_active_pokemon if f is not None and not f.fainted]
        if not options:
            return None

        def matchup(mon):
            out = max((D.hit(battle, mon, f, m).mean for f in foes for m in mon.moves.values()), default=0.0)
            inc = max((D.hit(battle, f, mon, m).mean for f in foes for m in D.threat_moves(f)), default=0.0)
            return out - inc

        return max(options, key=matchup)

    def teampreview(self, battle):
        return self.random_teampreview(battle)


OPPONENTS = {
    "random": SafeRandomPlayer,
    "max_damage": MegaMaxBasePowerPlayer,
    "heuristic": MegaSimpleHeuristicsPlayer,
    "damage": DamagePlayer,
}


class PolicyPlayer(Player):
    """A Player whose moves come from a MaskablePPO policy network.

    The policy sees exactly the training observation/action interface
    (embed_double_battle + the 2x107 masked action space), so a policy
    trained in VGCDoublesEnv drops in unchanged. Megas need no special
    handling: mega actions are part of the action space.

    `deterministic=True` for evaluation; `False` for self-play opponents,
    where sampled actions give the learner a varied opponent and stop a
    single deterministic line from being farmed.

    `damage_check=True` lets the damage calculator pick among the policy's
    favourite attacks (damage_check.py); joint-action policies only.
    `turn_order=True` adds turn_order.py to that check (and implies it).
    """

    def __init__(self, policy=None, deterministic: bool = True, damage_check: bool = False,
                 turn_order: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        damage_check = damage_check or turn_order
        self._turn_order = turn_order
        if damage_check and policy is not None and not isinstance(policy.action_space, Discrete):
            raise ValueError("damage_check needs a joint-action policy")
        self._damage_check = damage_check
        self._policy = policy
        self._deterministic = deterministic
        self._pending_policy = None
        self._policy_battle = None

    def set_policy(self, policy) -> None:
        if self._policy is None:
            self._policy = policy
        else:
            self._pending_policy = policy

    def teampreview(self, battle):
        if not isinstance(self._policy.action_space, Discrete):
            return self.random_teampreview(battle)
        self._activate_policy(battle)
        team = list(battle.team.values())
        previous = [m.selected_in_teampreview for m in team]
        picked = []
        try:
            for _ in range(2):
                observation = embed_for_policy(self._policy, battle)
                mask = joint_mask(VGCDoublesEnv.get_action_mask(battle))
                action, _ = self._policy.predict(observation,
                    deterministic=self._deterministic, action_masks=mask)
                pair = decode_action(action)
                picked.extend(map(int, pair))
                for index in pair:
                    team[index - 1]._selected_in_teampreview = True
        finally:
            for mon, selected in zip(team, previous):
                mon._selected_in_teampreview = selected
        return "/team " + "".join(map(str, picked))

    def _activate_policy(self, battle):
        if battle.battle_tag != self._policy_battle:
            if self._pending_policy is not None:
                self._policy = self._pending_policy
                self._pending_policy = None
            self._policy_battle = battle.battle_tag

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        self._activate_policy(battle)
        assert self._policy is not None, "set_policy() before battling"
        observation = embed_for_policy(self._policy, battle)
        action_mask = np.array(VGCDoublesEnv.get_action_mask(battle), dtype=bool)
        if isinstance(self._policy.action_space, Discrete):
            mask = joint_mask(action_mask)
            if self._turn_order and not any(battle.force_switch):
                from showdown_vgc_agent.turn_order import block_wasted
                mask = block_wasted(battle, mask)
            action, _ = self._policy.predict(
                observation, deterministic=self._deterministic, action_masks=mask,
            )
            if self._damage_check and not any(battle.force_switch):
                from showdown_vgc_agent.damage_check import action_probabilities, checked_action
                probs = action_probabilities(self._policy, observation, mask)
                action, _ = checked_action(battle, probs, int(action), self._turn_order)
            return VGCDoublesEnv.action_to_order(decode_action(action), battle, strict=True)
        action, _ = self._policy.predict(
            observation, deterministic=self._deterministic, action_masks=action_mask
        )
        action = self._resolve_slot_conflict(action, action_mask, observation)
        return VGCDoublesEnv.action_to_order(np.asarray(action), battle, strict=False)

    def _resolve_slot_conflict(self, action, action_mask, observation):
        """Stop both slots from claiming the same switch target.

        The two action heads are independent and the per-slot masks cannot
        express a joint constraint, so both slots can name the same bench
        mon (or both pass). poke-env rejects that and falls back to a
        *fully random* turn, which is much worse than the second-choice
        move - and it bites hardest under deterministic evaluation, where
        the two heads reliably agree: 19 of 400 benchmark battles hit it.

        Re-running the prediction with that option struck from the second
        slot's mask yields its next-best legal action instead. Only
        actions 0-TEAM_SIZE (pass and the six switches) can collide;
        move actions target a slot and are independent.
        """
        if action[0] != action[1] or action[0] > TEAM_SIZE:
            return action
        per_slot = len(action_mask) // 2
        mask = action_mask.reshape(2, per_slot).copy()
        mask[1, action[1]] = False
        if not mask[1].any():
            return action  # nothing else is legal; let poke-env handle it
        resolved, _ = self._policy.predict(
            observation,
            deterministic=self._deterministic,
            action_masks=mask.reshape(-1),
        )
        return resolved


class LeaguePlayer(PolicyPlayer):
    """Frozen policy opponents with a scripted anchor to limit forgetting."""

    def __init__(self, seed=None, anchor: str = "heuristic", anchor_share: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= anchor_share <= 1:
            raise ValueError("anchor_share must be between zero and one")
        self._anchor = OPPONENTS[anchor](
            battle_format=kwargs.get("battle_format"), start_listening=False)
        self._anchor_share = anchor_share
        self._rng = random.Random(seed)
        self._match = None
        self._use_snapshot = True

    def _select_opponent(self, battle):
        if self._match != battle.battle_tag:
            self._match = battle.battle_tag
            self._use_snapshot = self._rng.random() >= self._anchor_share

    def choose_move(self, battle):
        self._select_opponent(battle)
        return super().choose_move(battle) if self._use_snapshot else self._anchor.choose_move(battle)

    def teampreview(self, battle):
        self._select_opponent(battle)
        return super().teampreview(battle) if self._use_snapshot else self._anchor.teampreview(battle)
