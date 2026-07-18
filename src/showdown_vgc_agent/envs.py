from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.environment.doubles_env import DoublesEnv

MAX_MOVES_PER_POKEMON = 4
OWN_ACTIVE_SLOTS = 2
OPPONENT_ACTIVE_SLOTS = 2

# Per active pokemon on our side: (base_power, accuracy) per move, plus hp
# fraction and fainted flag.
_OWN_MON_FEATURES = MAX_MOVES_PER_POKEMON * 2 + 2
# We can only see the opponent's hp fraction and fainted flag, not their
# moves, until we've scouted them.
_OPPONENT_MON_FEATURES = 2

OBSERVATION_SIZE = (
    OWN_ACTIVE_SLOTS * _OWN_MON_FEATURES
    + OPPONENT_ACTIVE_SLOTS * _OPPONENT_MON_FEATURES
)


def embed_double_battle(battle: DoubleBattle) -> np.ndarray:
    """Feature embedding for a doubles battle state.

    Standalone so it can be reused both by VGCDoublesEnv (training) and by
    a plain Player (ladder play with a trained model) without needing a
    live env instance.
    """
    features: list[float] = []
    for mon in battle.active_pokemon:
        features.extend(_embed_own_mon(mon))
    for mon in battle.opponent_active_pokemon:
        features.extend(_embed_opponent_mon(mon))
    return np.array(features, dtype=np.float32)


def _embed_own_mon(mon) -> list[float]:
    if mon is None:
        return [0.0] * _OWN_MON_FEATURES
    move_features: list[float] = []
    moves = list(mon.moves.values())[:MAX_MOVES_PER_POKEMON]
    for move in moves:
        move_features.append((move.base_power or 0) / 150.0)
        move_features.append(move.accuracy if move.accuracy else 1.0)
    while len(move_features) < MAX_MOVES_PER_POKEMON * 2:
        move_features.append(0.0)
    return move_features + [mon.current_hp_fraction, float(mon.fainted)]


def _embed_opponent_mon(mon) -> list[float]:
    if mon is None:
        return [0.0, 0.0]
    return [mon.current_hp_fraction, float(mon.fainted)]


class VGCDoublesEnv(DoublesEnv):
    """Gen 9 VGC (doubles) Showdown environment with a hand-rolled feature embedding.

    This is a starting point, not a tuned feature set: it only looks at the
    two active pokemon on each side. Extending it with bench information,
    field/weather/terrain state, and move types is the natural next step
    once self-play training is up and running end to end.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        low = -np.ones(OBSERVATION_SIZE, dtype=np.float32)
        high = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        self.observation_spaces = {
            agent: Box(low=low, high=high, dtype=np.float32)
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: DoubleBattle) -> np.ndarray:
        return embed_double_battle(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=2.0,
            hp_value=1.0,
            status_value=0.5,
            victory_value=30.0,
        )
