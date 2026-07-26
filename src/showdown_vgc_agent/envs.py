"""Observation embedding and the VGC doubles Gymnasium environment.

Observation layout (a single flat Box so the existing action-mask
wrapper is unchanged). The trailing CATEGORICAL block holds integer
vocab indices that VGCFeaturesExtractor turns into learned embeddings;
everything before it is continuous in [0, 1].

  GLOBAL      (9)    weather x4, trick room, tailwind own/opp, fainted own/opp
  ACTIVE      (38)   own 2 actives: 4 moves x [bp, acc, eff vs opp0, eff vs
                     opp1] + can_mega; opp 2 actives: threat vs our two actives
  ROSTER      (288)  all 6 own + 6 opp slots (BENCH INCLUDED), per mon:
                     is_active, is_revealed, is_fainted, hp_frac, has_status,
                     speed_norm, defensive_type_profile(18)
  CATEGORICAL (24)   12 item indices then 12 ability indices (own slots first)

Own mons are fully known. Opponent mons follow closed-team-sheet rules:
their species/typing are public from team preview, but hp/status/item/
ability appear only once revealed in battle (item/ability index 0 = not
yet revealed).
"""

from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from poke_env.battle import AbstractBattle, DoubleBattle, Field, SideCondition, Status, Weather
from poke_env.data import GenData
from poke_env.environment.doubles_env import DoublesEnv

from showdown_vgc_agent.vocab import (
    N_TYPES,
    ability_index,
    defensive_type_profile,
    item_index,
)

MAX_MOVES_PER_POKEMON = 4
TEAM_SIZE = 6
ACTIVE_SLOTS = 2

_TYPE_CHART = GenData.from_gen(9).type_chart
_MAX_EFFECTIVENESS = 4.0
_MAX_SPEED = 300.0

# --- block sizes ---
_GLOBAL = 4 + 1 + 2 + 2
_OWN_ACTIVE = MAX_MOVES_PER_POKEMON * (2 + ACTIVE_SLOTS) + 1  # moves + can_mega
_OPP_ACTIVE = ACTIVE_SLOTS  # threat vs our two actives
_ACTIVE = ACTIVE_SLOTS * _OWN_ACTIVE + ACTIVE_SLOTS * _OPP_ACTIVE
_ROSTER_MON = 6 + N_TYPES  # 6 scalars + defensive profile
_ROSTER = 2 * TEAM_SIZE * _ROSTER_MON

N_CONTINUOUS = _GLOBAL + _ACTIVE + _ROSTER
N_CATEGORICAL = 2 * (2 * TEAM_SIZE)  # item idx + ability idx per mon, both sides
OBSERVATION_SIZE = N_CONTINUOUS + N_CATEGORICAL

# Index at which the item/ability blocks start within the flat vector; the
# feature extractor slices here. Items occupy [ITEM_OFFSET, ITEM_OFFSET+12),
# abilities the following 12.
ITEM_OFFSET = N_CONTINUOUS
ABILITY_OFFSET = N_CONTINUOUS + 2 * TEAM_SIZE


def _effectiveness(attack_type, target) -> float:
    if attack_type is None or target is None or target.fainted:
        return 0.0
    types = target.types
    if not types or types[0] is None:
        return 0.0
    return attack_type.damage_multiplier(
        types[0], types[1] if len(types) > 1 else None, type_chart=_TYPE_CHART
    )


def _has_status(mon) -> float:
    return float(mon is not None and mon.status is not None and mon.status != Status.FNT)


def _speed_norm(mon, own: bool) -> float:
    # Own stats come from the server request (Champions stat points baked in);
    # for the opponent only base speed is public.
    speed = None
    if own and mon.stats:
        speed = mon.stats.get("spe")
    if not speed:
        speed = mon.base_stats["spe"]
    return min(speed / _MAX_SPEED, 1.0)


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

    cont.extend(_embed_globals(battle))

    own_actives = battle.active_pokemon
    opp_actives = battle.opponent_active_pokemon
    for pos in range(ACTIVE_SLOTS):
        cont.extend(_embed_own_active(battle, own_actives[pos], pos, opp_actives))
    for opp in opp_actives:
        cont.extend(_embed_opp_active(opp, own_actives))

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

    features = np.array(cont + item_idx + ability_idx, dtype=np.float32)
    assert features.shape == (OBSERVATION_SIZE,), features.shape
    return features


def _embed_globals(battle: DoubleBattle) -> list[float]:
    weather = battle.weather
    return [
        float(Weather.SUNNYDAY in weather or Weather.DESOLATELAND in weather),
        float(Weather.RAINDANCE in weather or Weather.PRIMORDIALSEA in weather),
        float(Weather.SANDSTORM in weather),
        float(Weather.SNOWSCAPE in weather or Weather.HAIL in weather),
        float(Field.TRICK_ROOM in battle.fields),
        float(SideCondition.TAILWIND in battle.side_conditions),
        float(SideCondition.TAILWIND in battle.opponent_side_conditions),
        sum(m.fainted for m in battle.team.values()) / 4.0,
        sum(m.fainted for m in battle.opponent_team.values()) / 4.0,
    ]


def _embed_own_active(battle, mon, slot: int, opponents) -> list[float]:
    if mon is None:
        return [0.0] * _OWN_ACTIVE
    feats: list[float] = []
    for move in list(mon.moves.values())[:MAX_MOVES_PER_POKEMON]:
        is_attack = (move.base_power or 0) > 0
        feats.append((move.base_power or 0) / 150.0)
        feats.append(move.accuracy if move.accuracy else 1.0)
        for opp in opponents:
            feats.append((_effectiveness(move.type, opp) if is_attack else 0.0) / _MAX_EFFECTIVENESS)
    while len(feats) < MAX_MOVES_PER_POKEMON * (2 + ACTIVE_SLOTS):
        feats.append(0.0)
    feats.append(float(battle.can_mega_evolve[slot]))
    return feats


def _embed_opp_active(mon, own_actives) -> list[float]:
    if mon is None:
        return [0.0] * _OPP_ACTIVE
    return [
        max((_effectiveness(t, own) for t in mon.types), default=0.0) / _MAX_EFFECTIVENESS
        for own in own_actives
    ]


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
        _has_status(mon) if revealed else 0.0,
        _speed_norm(mon, own=revealed and mon.stats is not None and any(mon.stats.values())),
        *defensive_type_profile(mon),
    ]


class VGCDoublesEnv(DoublesEnv):
    """Gen 9 VGC (doubles) Showdown environment.

    The observation covers both teams' full rosters (active and bench),
    tactical move/type-effectiveness detail for the current active mons,
    global field state, and learned embeddings of each mon's item and
    ability (closed-team-sheet: opponent item/ability appear only once
    revealed). See the module docstring for the exact layout.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        low = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        high = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        # Categorical slots hold vocab indices, not [0, 1] values.
        from showdown_vgc_agent.vocab import N_ABILITIES, N_ITEMS

        high[ITEM_OFFSET:ABILITY_OFFSET] = N_ITEMS - 1
        high[ABILITY_OFFSET:OBSERVATION_SIZE] = N_ABILITIES - 1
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
