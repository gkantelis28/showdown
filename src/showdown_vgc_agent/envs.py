from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from poke_env.battle import (
    AbstractBattle,
    DoubleBattle,
    Field,
    Move,
    Pokemon,
    SideCondition,
    Status,
    Weather,
)
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player.battle_order import DoubleBattleOrder, SingleBattleOrder

MAX_MOVES_PER_POKEMON = 4
TEAM_SIZE = 6
ACTIVE_SLOTS = 2

# Non-fainted statuses, in a fixed order for one-hot encoding.
_STATUSES = [Status.BRN, Status.FRZ, Status.PAR, Status.PSN, Status.SLP, Status.TOX]
_BOOST_KEYS = ["atk", "def", "spa", "spd", "spe"]
_WEATHERS = [
    Weather.SUNNYDAY,
    Weather.RAINDANCE,
    Weather.SANDSTORM,
    Weather.SNOWSCAPE,
    Weather.DESOLATELAND,
    Weather.PRIMORDIALSEA,
]
_FIELDS = [
    Field.TRICK_ROOM,
    Field.GRASSY_TERRAIN,
    Field.ELECTRIC_TERRAIN,
    Field.PSYCHIC_TERRAIN,
    Field.MISTY_TERRAIN,
    Field.GRAVITY,
]
_SIDE_CONDITIONS = [
    SideCondition.REFLECT,
    SideCondition.LIGHT_SCREEN,
    SideCondition.AURORA_VEIL,
    SideCondition.TAILWIND,
]

# Per move: base power, accuracy, pp fraction, effectiveness vs each of the
# two opposing active slots.
_MOVE_FEATURES = 3 + ACTIVE_SLOTS
# Per own team slot: hp, fainted, active-in-slot flags, status one-hot,
# boosts, and per-move features.
_OWN_MON_FEATURES = (
    2 + ACTIVE_SLOTS + len(_STATUSES) + len(_BOOST_KEYS)
    + MAX_MOVES_PER_POKEMON * _MOVE_FEATURES
)
# Per opponent team slot (only what's observable): hp, fainted, active-in-slot
# flags, status one-hot, boosts.
_OPPONENT_MON_FEATURES = 2 + ACTIVE_SLOTS + len(_STATUSES) + len(_BOOST_KEYS)
# Battle-global features: weather, fields, both sides' screens/tailwind,
# per-slot tera/mega availability, per-slot force-switch, teampreview flag.
_GLOBAL_FEATURES = (
    len(_WEATHERS) + len(_FIELDS) + 2 * len(_SIDE_CONDITIONS)
    + 2 * ACTIVE_SLOTS + ACTIVE_SLOTS + 1
)

OBSERVATION_SIZE = (
    TEAM_SIZE * _OWN_MON_FEATURES
    + TEAM_SIZE * _OPPONENT_MON_FEATURES
    + _GLOBAL_FEATURES
)


def _embed_move(move: Move, opponents: list[Pokemon | None]) -> list[float]:
    features = [
        (move.base_power or 0) / 150.0,
        move.accuracy if move.accuracy else 1.0,
        move.current_pp / move.max_pp if move.max_pp else 0.0,
    ]
    for opp in opponents:
        if opp is None or move.base_power == 0:
            features.append(0.0)
        else:
            # 0 / 0.25 / 0.5 / 1 / 2 / 4 -> roughly [-1, 1] on a log2 scale
            multiplier = opp.damage_multiplier(move)
            features.append(np.log2(multiplier) / 2.0 if multiplier > 0 else -1.5)
    return features


def _embed_mon_common(
    mon: Pokemon, active: list[Pokemon | None]
) -> list[float]:
    features = [mon.current_hp_fraction, float(mon.fainted)]
    features += [float(mon is slot_mon) for slot_mon in active]
    features += [float(mon.status is s) for s in _STATUSES]
    features += [mon.boosts.get(k, 0) / 6.0 for k in _BOOST_KEYS]
    return features


def embed_double_battle(battle: DoubleBattle) -> np.ndarray:
    """Feature embedding for a doubles battle state.

    Standalone so it can be reused both by VGCDoublesEnv (training) and by
    a plain Player (ladder play with a trained model) without needing a
    live env instance.
    """
    own_active = battle.active_pokemon
    opp_active = battle.opponent_active_pokemon
    features: list[float] = []

    own_mons = list(battle.team.values())[:TEAM_SIZE]
    for mon in own_mons:
        features += _embed_mon_common(mon, own_active)
        moves = list(mon.moves.values())[:MAX_MOVES_PER_POKEMON]
        for move in moves:
            features += _embed_move(move, opp_active)
        features += [0.0] * (
            (MAX_MOVES_PER_POKEMON - len(moves)) * _MOVE_FEATURES
        )
    features += [0.0] * ((TEAM_SIZE - len(own_mons)) * _OWN_MON_FEATURES)

    # The opponent dict only contains revealed mons; unrevealed slots are
    # zero-padded.
    opp_mons = list(battle.opponent_team.values())[:TEAM_SIZE]
    for mon in opp_mons:
        features += _embed_mon_common(mon, opp_active)
    features += [0.0] * ((TEAM_SIZE - len(opp_mons)) * _OPPONENT_MON_FEATURES)

    features += [float(w in battle.weather) for w in _WEATHERS]
    features += [float(f in battle.fields) for f in _FIELDS]
    features += [float(sc in battle.side_conditions) for sc in _SIDE_CONDITIONS]
    features += [
        float(sc in battle.opponent_side_conditions) for sc in _SIDE_CONDITIONS
    ]
    features += [float(bool(battle.can_tera[slot])) for slot in range(ACTIVE_SLOTS)]
    features += [
        float(bool(battle.can_mega_evolve[slot])) for slot in range(ACTIVE_SLOTS)
    ]
    features += [float(bool(battle.force_switch[slot])) for slot in range(ACTIVE_SLOTS)]
    features.append(float(battle.teampreview))

    return np.array(features, dtype=np.float32)


class VGCDoublesEnv(DoublesEnv):
    """VGC doubles Showdown environment with a hand-rolled feature embedding.

    The observation covers both full teams (opponent side limited to
    revealed information), per-move type effectiveness against the current
    opposing actives, field/weather/side conditions, and Tera/Mega
    availability. Not yet encoded: items, abilities, revealed opponent
    moves, Tera types, and protect/Fake Out counters.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        low = np.full(OBSERVATION_SIZE, -2.0, dtype=np.float32)
        high = np.full(OBSERVATION_SIZE, 2.0, dtype=np.float32)
        self.observation_spaces = {
            agent: Box(low=low, high=high, dtype=np.float32)
            for agent in self.possible_agents
        }

    @staticmethod
    def action_to_order(
        action: np.ndarray, battle: DoubleBattle, fake: bool = False, strict: bool = True
    ):
        # poke-env 0.15 mishandles teampreview on current Showdown servers
        # in two ways: valid_orders only contains the 4 bench mons (the
        # server marks the lead slots as active in the preview request), so
        # legal picks of slots 1-2 get rejected; and its random fallback can
        # then repeat an already-selected mon, producing a duplicate /team
        # order that the server silently drops - deadlocking the battle.
        # Convert teampreview actions ourselves, deduping deterministically.
        if battle.teampreview:
            team = list(battle.team.values())
            picks: list[int] = []

            def in_range(slot: int) -> bool:
                return 1 <= slot <= len(team) and slot not in picks

            def unselected(slot: int) -> bool:
                # SingleAgentWrapper pre-marks the opponent's picks as
                # selected before this conversion runs, so a marked slot is
                # still a legitimate explicit action - the flags only guide
                # replacement picks for duplicates.
                return in_range(slot) and not team[slot - 1].selected_in_teampreview

            for value in action:
                slot = int(value)
                if not in_range(slot):
                    slot = next(
                        (i for i in range(1, len(team) + 1) if unselected(i)),
                        next(i for i in range(1, len(team) + 1) if in_range(i)),
                    )
                picks.append(slot)
            return DoubleBattleOrder(
                SingleBattleOrder(team[picks[0] - 1]),
                SingleBattleOrder(team[picks[1] - 1]),
            )
        return DoublesEnv.action_to_order(action, battle, fake=fake, strict=strict)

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
