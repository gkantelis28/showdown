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
from poke_env.battle import DoubleBattle, Move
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


OPPONENTS = {
    "random": SafeRandomPlayer,
    "max_damage": MegaMaxBasePowerPlayer,
    "heuristic": MegaSimpleHeuristicsPlayer,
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
    """

    def __init__(self, policy=None, deterministic: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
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
            action, _ = self._policy.predict(
                observation, deterministic=self._deterministic,
                action_masks=joint_mask(action_mask),
            )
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

    def __init__(self, seed=None, **kwargs):
        super().__init__(**kwargs)
        self._anchor = MegaSimpleHeuristicsPlayer(
            battle_format=kwargs.get("battle_format"), start_listening=False)
        self._rng = random.Random(seed)
        self._match = None
        self._use_snapshot = True

    def _select_opponent(self, battle):
        if self._match != battle.battle_tag:
            self._match = battle.battle_tag
            self._use_snapshot = self._rng.random() < 0.8

    def choose_move(self, battle):
        self._select_opponent(battle)
        return super().choose_move(battle) if self._use_snapshot else self._anchor.choose_move(battle)

    def teampreview(self, battle):
        self._select_opponent(battle)
        return super().teampreview(battle) if self._use_snapshot else self._anchor.teampreview(battle)
