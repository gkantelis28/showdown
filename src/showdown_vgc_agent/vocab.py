"""Item / ability / move vocabulary and type helpers for the observation.

The item and ability vocabularies are the sets legal in
gen9championsvgc2026regmb (Champions re-legalizes "Past" content, so the
set is much larger than base gen 9 - all mega stones, Choice items,
Assault Vest, etc.). They are generated from the local Showdown
checkout's champions mod; see data/reg_mb_vocab.json.

The move vocabulary is every gen 9 move (from poke-env's own dex), not
just the ones the format's teams currently run: the table costs almost
nothing and an out-of-distribution move must never collide with a real
one. It is pinned in the same JSON so indices stay stable across
poke-env upgrades - shifting indices would silently invalidate every
trained model's move embedding.

Index 0 is reserved for "unknown or none" so that an unrevealed
opponent item/ability/move (closed team sheets) and a truly item-less
mon both map to a dedicated embedding slot rather than a real value.

Regenerate the vocab (after a Showdown update) with:
    node -e '<see git history / README>' > data/reg_mb_vocab.json
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from poke_env.battle import MoveCategory, PokemonType, Target
from poke_env.data import GenData, to_id_str

from showdown_vgc_agent.config import BATTLE_FORMAT

_VOCAB_PATH = Path(__file__).parent / "data" / (
    "reg_mc_vocab.json" if BATTLE_FORMAT.endswith("regmc") else "reg_mb_vocab.json"
)
_UNKNOWN = 0  # shared index for unknown / none

_vocab = json.loads(_VOCAB_PATH.read_text())
# index 0 reserved -> real entries start at 1
ITEM_TO_IDX = {name: i for i, name in enumerate(_vocab["items"], start=1)}
ABILITY_TO_IDX = {name: i for i, name in enumerate(_vocab["abilities"], start=1)}
MOVE_TO_IDX = {name: i for i, name in enumerate(_vocab["moves"], start=1)}

# Embedding table sizes (include the reserved 0 slot).
N_ITEMS = len(ITEM_TO_IDX) + 1
N_ABILITIES = len(ABILITY_TO_IDX) + 1
N_MOVES = len(MOVE_TO_IDX) + 1

# Targets that hit both opposing slots at once. Spread vs single-target is
# a first-class doubles decision (and applies the 0.75x spread modifier),
# so it gets its own feature rather than being left for the net to infer.
# ALL_ADJACENT (Earthquake, Surf) additionally hits our own partner, which
# is a different decision from ALL_ADJACENT_FOES (Heat Wave, Rock Slide) -
# hence two flags rather than one.
_SPREAD_TARGETS = {Target.ALL_ADJACENT_FOES, Target.ALL_ADJACENT}
_HITS_ALLY_TARGETS = {Target.ALL_ADJACENT}
# Priority in gen 9 spans -7 (Trick Room) to +5 (Helping Hand).
_MIN_PRIORITY, _MAX_PRIORITY = -7, 5

# Statuses in a fixed order for one-hot encoding (FNT is covered by the
# roster block's is_fainted flag, so it is deliberately absent here).
STATUSES = ["BRN", "FRZ", "PAR", "PSN", "SLP", "TOX"]
N_STATUSES = len(STATUSES)

# Boostable stats, in the order poke-env's `boosts` dict uses.
BOOST_STATS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
N_BOOSTS = len(BOOST_STATS)

_UNKNOWN_ITEM = GenData.from_gen(9).UNKNOWN_ITEM

# Fixed ordering of the 18 real attacking types for the defensive profile.
ATTACK_TYPES = [t for t in PokemonType if t.name in GenData.from_gen(9).type_chart]
N_TYPES = len(ATTACK_TYPES)
_TYPE_CHART = GenData.from_gen(9).type_chart


def item_index(mon) -> int:
    """Vocab index of a mon's item; 0 if unknown (closed sheets) or none."""
    item = getattr(mon, "item", None)
    if not item or item == _UNKNOWN_ITEM:
        return _UNKNOWN
    return ITEM_TO_IDX.get(to_id_str(item), _UNKNOWN)


def ability_index(mon) -> int:
    """Vocab index of a mon's ability; 0 if not yet revealed."""
    ability = getattr(mon, "ability", None)
    if not ability:
        return _UNKNOWN
    return ABILITY_TO_IDX.get(to_id_str(ability), _UNKNOWN)


def move_index(move) -> int:
    """Vocab index of a move; 0 for an empty slot / unrevealed move."""
    if move is None:
        return _UNKNOWN
    return MOVE_TO_IDX.get(to_id_str(move.id), _UNKNOWN)


# Number of scalars move_properties returns.
N_MOVE_PROPS = 10


def move_properties(move) -> list[float]:
    """Tactical scalars for one move slot, all normalized to [0, 1].

    These are the properties that decide *how* a move is used rather than
    which move it is: category, priority, spread, protect, PP. Move
    identity itself is carried separately by a learned embedding
    (move_index), because the observation cannot otherwise tell e.g.
    Protect from Trick Room - both are 0 base power, 100% accuracy status
    moves and were previously encoded identically.
    """
    if move is None:
        return [0.0] * N_MOVE_PROPS
    category = move.category
    return [
        min((move.base_power or 0) / 150.0, 1.0),
        move.accuracy if move.accuracy else 1.0,
        float(category == MoveCategory.PHYSICAL),
        float(category == MoveCategory.SPECIAL),
        float(category == MoveCategory.STATUS),
        (move.priority - _MIN_PRIORITY) / (_MAX_PRIORITY - _MIN_PRIORITY),
        float(move.target in _SPREAD_TARGETS),
        float(move.target in _HITS_ALLY_TARGETS),
        float(bool(move.is_protect_move)),
        (move.current_pp / move.max_pp) if move.max_pp else 0.0,
    ]


def status_one_hot(mon) -> list[float]:
    """6-dim one-hot of a mon's non-faint status (all zero if healthy)."""
    if mon is None or mon.status is None:
        return [0.0] * N_STATUSES
    name = mon.status.name
    return [float(name == s) for s in STATUSES]


def boost_vector(mon) -> list[float]:
    """Stat boosts in [0, 1], with the neutral 0 stage mapped to 0.5.

    Intimidate, Icy Wind, Swords Dance and friends are everywhere in VGC
    and were entirely invisible to earlier observations.
    """
    if mon is None:
        return [0.5] * N_BOOSTS
    boosts = mon.boosts or {}
    return [(boosts.get(stat, 0) + 6) / 12.0 for stat in BOOST_STATS]


@lru_cache(maxsize=2048)
def _defensive_profile_for_types(type1: PokemonType, type2: PokemonType | None) -> tuple[float, ...]:
    return tuple(
        atk.damage_multiplier(type1, type2, type_chart=_TYPE_CHART) / 4.0
        for atk in ATTACK_TYPES
    )


def defensive_type_profile(mon) -> list[float]:
    """18-dim vector: normalized damage each attacking type deals to `mon`.

    Encodes the full (possibly dual-type) defensive typing compactly, so
    the network doesn't have to learn type interactions from one-hots.
    Normalized by /4 (the 4x ceiling) into [0, 1].
    """
    if mon is None:
        return [0.0] * N_TYPES
    types = mon.types
    if not types or types[0] is None:
        return [0.0] * N_TYPES
    return list(_defensive_profile_for_types(types[0], types[1] if len(types) > 1 else None))
