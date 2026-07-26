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
from poke_env.battle import DoubleBattle, Move
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder, DoubleBattleOrder

from showdown_vgc_agent.envs import VGCDoublesEnv, embed_double_battle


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
            for pos, sub in enumerate((order.first_order, order.second_order)):
                if (
                    battle.can_mega_evolve[pos]
                    and isinstance(sub.order, Move)
                    and random.random() < self.MEGA_PROB
                ):
                    sub.mega = True
                    break  # one mega per side per battle
        return order


class MegaMaxBasePowerPlayer(StochasticMegaMixin, MaxBasePowerPlayer):
    pass


class MegaSimpleHeuristicsPlayer(StochasticMegaMixin, SimpleHeuristicsPlayer):
    pass


OPPONENTS = {
    "random": RandomPlayer,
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

    def set_policy(self, policy) -> None:
        self._policy = policy

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        assert self._policy is not None, "set_policy() before battling"
        observation = embed_double_battle(battle)
        action_mask = np.array(VGCDoublesEnv.get_action_mask(battle), dtype=bool)
        action, _ = self._policy.predict(
            observation, deterministic=self._deterministic, action_masks=action_mask
        )
        return VGCDoublesEnv.action_to_order(np.asarray(action), battle, strict=False)
