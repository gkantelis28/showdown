"""Observation embedding and the VGC doubles Gymnasium environment.

Observation layout (a single flat Box so the existing action-mask
wrapper is unchanged). The trailing CATEGORICAL block holds integer
vocab indices that VGCFeaturesExtractor turns into learned embeddings;
everything before it is continuous in [0, 1].

  GLOBAL      (22)   weather x4, trick room, terrain x4, own side x5
                     (tailwind/reflect/light screen/aurora veil/safeguard),
                     opp side x5, fainted own/opp, turn
  OWN ACTIVE  (118)  our 2 actives: 4 move slots x [9 move properties +
                     effectiveness vs each opposing active], status,
                     boosts, protect counter, can_mega
  OPP ACTIVE  (122)  their 2 actives: same move detail over *revealed*
                     moves, how many are revealed, status, boosts,
                     protect counter, type threat vs our actives
  ROSTER      (336)  all 6 own + 6 opp slots (BENCH INCLUDED), per mon:
                     is_active, is_revealed, is_fainted, hp_frac,
                     has_status, 5 stats, defensive_type_profile(18)
  CATEGORICAL (40)   12 item, 12 ability, then 16 move indices (our 2
                     actives' 4 moves, then their 2 actives' revealed 4)

Own mons are fully known. Opponent mons follow closed-team-sheet rules:
their species/typing are public from team preview, but hp/status/item/
ability/moves appear only once revealed in battle (index 0 = not yet
revealed).

Why v4 exists: v3 encoded a move as [base power, accuracy, effectiveness]
only, which made every 0-power status move the *identical vector* -
Protect, Helping Hand, Wide Guard, Baneful Bunker, Parting Shot, Trick
Room, Tailwind and Follow Me were indistinguishable, and boosts, protect
state and the opponent's revealed moves were absent entirely. v3
benchmarked 49.8% against the mega-heuristic versus v2's 64%. Move
identity now comes from a learned embedding and the tactical state the
format actually turns on is encoded explicitly.
"""

from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from poke_env.battle import AbstractBattle, DoubleBattle, Field, SideCondition, Status, Weather
from poke_env.data import GenData
from poke_env.environment.doubles_env import DoublesEnv

from showdown_vgc_agent.vocab import (
    N_BOOSTS,
    N_MOVE_PROPS,
    N_STATUSES,
    N_TYPES,
    ability_index,
    boost_vector,
    defensive_type_profile,
    item_index,
    move_index,
    move_properties,
    status_one_hot,
)

MAX_MOVES_PER_POKEMON = 4
TEAM_SIZE = 6
ACTIVE_SLOTS = 2

_TYPE_CHART = GenData.from_gen(9).type_chart
_MAX_EFFECTIVENESS = 4.0
_MAX_STAT = 300.0
# Champions computes non-HP stats as base + stat points + 20 (see the
# format notes in config.py). With no stat points and a neutral nature
# that is the floor estimate we use for an opponent whose spread is
# hidden, so own and opponent stats land on the same scale.
_CHAMPIONS_STAT_OFFSET = 20
_STAT_KEYS = ["atk", "def", "spa", "spd", "spe"]
_MAX_PROTECT_COUNTER = 3.0
_TYPICAL_BATTLE_TURNS = 20.0

# --- block sizes ---
_GLOBAL = 4 + 1 + 4 + 5 + 5 + 2 + 1
# per move slot: the shared property scalars + effectiveness vs each foe
_MOVE_SLOT = N_MOVE_PROPS + ACTIVE_SLOTS
_OWN_ACTIVE = (
    MAX_MOVES_PER_POKEMON * _MOVE_SLOT + N_STATUSES + N_BOOSTS + 1 + 1
)  # + protect counter + can_mega
_OPP_ACTIVE = (
    MAX_MOVES_PER_POKEMON * _MOVE_SLOT + 1 + N_STATUSES + N_BOOSTS + 1 + ACTIVE_SLOTS
)  # + n_revealed_moves ... + protect counter + type threat
_ACTIVE = ACTIVE_SLOTS * (_OWN_ACTIVE + _OPP_ACTIVE)
_ROSTER_MON = 5 + len(_STAT_KEYS) + N_TYPES  # flags/hp/status + stats + profile
_ROSTER = 2 * TEAM_SIZE * _ROSTER_MON

N_CONTINUOUS = _GLOBAL + _ACTIVE + _ROSTER
N_MOVE_SLOTS = 2 * ACTIVE_SLOTS * MAX_MOVES_PER_POKEMON  # ours then theirs
N_CATEGORICAL = 2 * (2 * TEAM_SIZE) + N_MOVE_SLOTS
OBSERVATION_SIZE = N_CONTINUOUS + N_CATEGORICAL

# Indices at which each categorical block starts within the flat vector;
# the feature extractor slices here.
ITEM_OFFSET = N_CONTINUOUS
ABILITY_OFFSET = ITEM_OFFSET + 2 * TEAM_SIZE
MOVE_OFFSET = ABILITY_OFFSET + 2 * TEAM_SIZE


def _effectiveness(attack_type, target) -> float:
    if attack_type is None or target is None or target.fainted:
        return 0.0
    types = target.types
    if not types or types[0] is None:
        return 0.0
    return attack_type.damage_multiplier(
        types[0], types[1] if len(types) > 1 else None, type_chart=_TYPE_CHART
    )


def _move_effectiveness(move, opponents) -> list[float]:
    """Effectiveness of `move` against each opposing active, or 0 for a
    status move (which deals no type-based damage)."""
    if move is None or (move.base_power or 0) <= 0:
        return [0.0] * ACTIVE_SLOTS
    return [_effectiveness(move.type, opp) / _MAX_EFFECTIVENESS for opp in opponents]


def _stat_norm(mon, stat: str) -> float:
    """A mon's stat on one scale for both sides.

    Our own stats come from the server request with Champions stat points
    already baked in. An opponent's spread is hidden, so we estimate from
    the public base stat with the same formula - previously the opponent
    contributed a raw *base* stat to a feature holding our *computed*
    stat, putting the two sides on different scales.
    """
    value = None
    stats = getattr(mon, "stats", None)
    if stats:
        value = stats.get(stat)
    if not value:
        value = mon.base_stats[stat] + _CHAMPIONS_STAT_OFFSET
    return min(value / _MAX_STAT, 1.0)


def _protect_norm(mon) -> float:
    """Consecutive-protect counter: successive Protects get likelier to
    fail, and the opponent's counter says whether theirs is safe to play
    around."""
    if mon is None:
        return 0.0
    return min((mon.protect_counter or 0) / _MAX_PROTECT_COUNTER, 1.0)


def _own_roster(battle: DoubleBattle) -> list:
    """Our 6 mons in team order (may be shorter before the first request)."""
    return list(battle.team.values())


def _opponent_roster(battle: DoubleBattle) -> list[tuple]:
    """(preview_mon, revealed_mon_or_None) for the opponent's 6 team-preview
    slots. Species/typing come from preview (public); live state comes from
    the revealed mon if it has appeared (closed sheets)."""
    revealed_by_species = {m.base_species: m for m in battle.opponent_team.values()}
    slots = []
    for preview in battle.teampreview_opponent_team:
        slots.append((preview, revealed_by_species.get(preview.base_species)))
    return slots


def embed_double_battle(battle: DoubleBattle) -> np.ndarray:
    """Feature embedding for a doubles battle state. Standalone so training
    (VGCDoublesEnv) and evaluation (PolicyPlayer) build identical inputs."""
    cont: list[float] = []
    item_idx: list[int] = []
    ability_idx: list[int] = []
    move_idx: list[int] = []

    cont.extend(_embed_globals(battle))

    own_actives = battle.active_pokemon
    opp_actives = battle.opponent_active_pokemon
    for pos in range(ACTIVE_SLOTS):
        block, moves = _embed_own_active(battle, own_actives[pos], pos, opp_actives)
        cont.extend(block)
        move_idx.extend(moves)
    for opp in opp_actives:
        block, moves = _embed_opp_active(opp, own_actives)
        cont.extend(block)
        move_idx.extend(moves)

    # Own roster (fully known)
    own = _own_roster(battle)
    for slot in range(TEAM_SIZE):
        mon = own[slot] if slot < len(own) else None
        cont.extend(_embed_roster_mon(mon, is_active=mon in own_actives, revealed=mon is not None))
        item_idx.append(item_index(mon) if mon else 0)
        ability_idx.append(ability_index(mon) if mon else 0)

    # Opponent roster (species public, rest only once revealed)
    opp_slots = _opponent_roster(battle)
    for slot in range(TEAM_SIZE):
        preview, revealed = opp_slots[slot] if slot < len(opp_slots) else (None, None)
        live = revealed if revealed is not None else preview
        cont.extend(
            _embed_roster_mon(
                live,
                is_active=revealed is not None and revealed in opp_actives,
                revealed=revealed is not None,
            )
        )
        # Only revealed items/abilities are known under closed sheets.
        item_idx.append(item_index(revealed) if revealed is not None else 0)
        ability_idx.append(ability_index(revealed) if revealed is not None else 0)

    features = np.array(cont + item_idx + ability_idx + move_idx, dtype=np.float32)
    assert features.shape == (OBSERVATION_SIZE,), features.shape
    return features


def _embed_globals(battle: DoubleBattle) -> list[float]:
    weather = battle.weather
    fields = battle.fields
    own_side = battle.side_conditions
    opp_side = battle.opponent_side_conditions
    screens = [
        SideCondition.TAILWIND,
        SideCondition.REFLECT,
        SideCondition.LIGHT_SCREEN,
        SideCondition.AURORA_VEIL,
        SideCondition.SAFEGUARD,
    ]
    return [
        float(Weather.SUNNYDAY in weather or Weather.DESOLATELAND in weather),
        float(Weather.RAINDANCE in weather or Weather.PRIMORDIALSEA in weather),
        float(Weather.SANDSTORM in weather),
        float(Weather.SNOWSCAPE in weather or Weather.HAIL in weather),
        float(Field.TRICK_ROOM in fields),
        float(Field.ELECTRIC_TERRAIN in fields),
        float(Field.GRASSY_TERRAIN in fields),
        float(Field.MISTY_TERRAIN in fields),
        float(Field.PSYCHIC_TERRAIN in fields),
        *[float(sc in own_side) for sc in screens],
        *[float(sc in opp_side) for sc in screens],
        sum(m.fainted for m in battle.team.values()) / 4.0,
        sum(m.fainted for m in battle.opponent_team.values()) / 4.0,
        min(battle.turn / _TYPICAL_BATTLE_TURNS, 1.0),
    ]


def _embed_own_active(battle, mon, slot: int, opponents) -> tuple[list[float], list[int]]:
    """Returns (continuous block, 4 move vocab indices)."""
    if mon is None:
        return [0.0] * _OWN_ACTIVE, [0] * MAX_MOVES_PER_POKEMON

    feats: list[float] = []
    moves = list(mon.moves.values())[:MAX_MOVES_PER_POKEMON]
    indices = [move_index(m) for m in moves]
    for pos in range(MAX_MOVES_PER_POKEMON):
        move = moves[pos] if pos < len(moves) else None
        feats.extend(move_properties(move))
        feats.extend(_move_effectiveness(move, opponents))
    indices += [0] * (MAX_MOVES_PER_POKEMON - len(indices))

    feats.extend(status_one_hot(mon))
    feats.extend(boost_vector(mon))
    feats.append(_protect_norm(mon))
    feats.append(float(battle.can_mega_evolve[slot]))
    return feats, indices


def _embed_opp_active(mon, own_actives) -> tuple[list[float], list[int]]:
    """Returns (continuous block, 4 move vocab indices).

    Only moves the opponent has actually used are known under closed team
    sheets; unrevealed slots stay at index 0 and all-zero properties. v3
    gave the opponent's actives 2 floats total (a type-derived threat
    score) and no move information at all.
    """
    if mon is None:
        return [0.0] * _OPP_ACTIVE, [0] * MAX_MOVES_PER_POKEMON

    feats: list[float] = []
    revealed = list(mon.moves.values())[:MAX_MOVES_PER_POKEMON]
    indices = [move_index(m) for m in revealed]
    for pos in range(MAX_MOVES_PER_POKEMON):
        move = revealed[pos] if pos < len(revealed) else None
        feats.extend(move_properties(move))
        feats.extend(_move_effectiveness(move, own_actives))
    indices += [0] * (MAX_MOVES_PER_POKEMON - len(indices))

    feats.append(len(revealed) / MAX_MOVES_PER_POKEMON)
    feats.extend(status_one_hot(mon))
    feats.extend(boost_vector(mon))
    feats.append(_protect_norm(mon))
    # Type threat: the best multiplier its STAB typing has on each of ours,
    # which still matters for the moves it has not revealed yet.
    feats.extend(
        max((_effectiveness(t, own) for t in mon.types), default=0.0) / _MAX_EFFECTIVENESS
        for own in own_actives
    )
    return feats, indices


def _embed_roster_mon(mon, is_active: bool, revealed: bool) -> list[float]:
    if mon is None:
        return [0.0] * _ROSTER_MON
    # hp/status are only meaningful once a mon has been revealed in battle;
    # an unrevealed opponent bench mon is assumed full-hp/no-status.
    return [
        float(is_active),
        float(revealed),
        float(mon.fainted),
        mon.current_hp_fraction if revealed else 1.0,
        float(revealed and mon.status is not None and mon.status != Status.FNT),
        *[_stat_norm(mon, stat) for stat in _STAT_KEYS],
        *defensive_type_profile(mon),
    ]


class VGCDoublesEnv(DoublesEnv):
    """Gen 9 VGC (doubles) Showdown environment.

    The observation covers both teams' full rosters (active and bench),
    per-move tactical detail for all four active mons including the
    opponent's revealed moves, boosts, protect state, field/side
    conditions, and learned embeddings of each mon's item, ability and
    each active's moves (closed-team-sheet: opponent information appears
    only once revealed). See the module docstring for the exact layout.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        low = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        high = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        # Categorical slots hold vocab indices, not [0, 1] values.
        from showdown_vgc_agent.vocab import N_ABILITIES, N_ITEMS, N_MOVES

        high[ITEM_OFFSET:ABILITY_OFFSET] = N_ITEMS - 1
        high[ABILITY_OFFSET:MOVE_OFFSET] = N_ABILITIES - 1
        high[MOVE_OFFSET:OBSERVATION_SIZE] = N_MOVES - 1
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
