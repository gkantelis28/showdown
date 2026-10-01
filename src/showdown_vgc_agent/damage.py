"""Damage estimates for observations and the damage-aware scripted player.

Wraps poke-env's gen 9 calculator (a port of Smogon's damage-calc) so
that it can be asked about any active pair from one side's view of a
doubles battle:

- Our stats are exact (from server requests). An opponent's spread is
  hidden under closed team sheets, so its stats are estimated with the
  Champions formula (HP = base + SP + 75, others = base + SP + 20) at a
  middling SP_GUESS stat points, neutral nature. They are filled in only
  for the duration of a calculation and then restored.
- Only revealed items and abilities are used, as the calculator sees them.
- An opponent whose moves are not all revealed is also credited with a
  STAB move of each of its types (STAB_PROXIES), so threats exist from
  turn 1 instead of only after the opponent has attacked.

All results are fractions of the defender's maximum HP; min/max are the
calculator's 85% and 100% rolls.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from poke_env.battle import DoubleBattle, Move, MoveCategory, Pokemon
from poke_env.calc.damage_calc_gen9 import calculate_damage

SP_GUESS = 16
# (physical, special) STAB stand-ins of roughly 75-95 base power.
STAB_PROXIES = {
    "NORMAL": ("bodyslam", "hypervoice"), "FIRE": ("firepunch", "flamethrower"),
    "WATER": ("liquidation", "surf"), "ELECTRIC": ("wildcharge", "thunderbolt"),
    "GRASS": ("seedbomb", "energyball"), "ICE": ("icepunch", "icebeam"),
    "FIGHTING": ("drainpunch", "aurasphere"), "POISON": ("poisonjab", "sludgebomb"),
    "GROUND": ("highhorsepower", "earthpower"), "FLYING": ("drillpeck", "airslash"),
    "PSYCHIC": ("zenheadbutt", "psychic"), "BUG": ("xscissor", "bugbuzz"),
    "ROCK": ("rockslide", "powergem"), "GHOST": ("shadowclaw", "shadowball"),
    "DRAGON": ("dragonclaw", "dragonpulse"), "DARK": ("crunch", "darkpulse"),
    "STEEL": ("ironhead", "flashcannon"), "FAIRY": ("playrough", "moonblast"),
}
_PROXY_MOVES: dict[str, Move] = {}
failures = 0  # calculator exceptions, for diagnostics


@dataclass(frozen=True)
class Hit:
    low: float   # fraction of the defender's max HP, minimum roll
    high: float  # maximum roll

    @property
    def mean(self) -> float:
        return (self.low + self.high) / 2


NO_HIT = Hit(0.0, 0.0)


def estimated_stats(mon: Pokemon) -> dict[str, int]:
    base = mon.base_stats
    stats = {k: base[k] + SP_GUESS + 20 for k in ("atk", "def", "spa", "spd", "spe")}
    stats["hp"] = base["hp"] + SP_GUESS + 75
    return stats


@contextmanager
def filled_stats(battle: DoubleBattle):
    """Give every known mon numeric stats for the calculator, then restore."""
    saved = []
    for team, own in ((battle.team, True), (battle.opponent_team, False)):
        for mon in team.values():
            saved.append((mon, mon._stats))
            guess = estimated_stats(mon)
            if own:
                known = {k: v for k, v in (mon._stats or {}).items() if v}
                mon._stats = {**guess, **known}
            else:
                mon._stats = guess
    try:
        yield
    finally:
        for mon, stats in saved:
            mon._stats = stats


def _identifier(battle: DoubleBattle, mon: Pokemon) -> str | None:
    for team in (battle.team, battle.opponent_team):
        for key, candidate in team.items():
            if candidate is mon:
                return key
    return None


def hit(battle: DoubleBattle, attacker: Pokemon, defender: Pokemon, move: Move) -> Hit:
    """Damage of `move` from attacker to defender; call inside filled_stats."""
    global failures
    if attacker is None or defender is None or defender.fainted or move.category == MoveCategory.STATUS:
        return NO_HIT
    a, d = _identifier(battle, attacker), _identifier(battle, defender)
    if a is None or d is None:
        return NO_HIT
    try:
        low, high = calculate_damage(a, d, move, battle)
    except Exception:  # calculator gaps (unusual moves/forms) must not stop a battle
        failures += 1
        return NO_HIT
    max_hp = defender._stats.get("hp") or 1
    return Hit(low / max_hp, high / max_hp)


def stab_proxies(mon: Pokemon) -> list[Move]:
    stats = estimated_stats(mon)
    index = 0 if stats["atk"] >= stats["spa"] else 1
    moves = []
    for t in mon.types:
        if t is None or t.name not in STAB_PROXIES:
            continue
        move_id = STAB_PROXIES[t.name][index]
        if move_id not in _PROXY_MOVES:
            _PROXY_MOVES[move_id] = Move(move_id, gen=9)
        moves.append(_PROXY_MOVES[move_id])
    return moves


def threat_moves(mon: Pokemon) -> list[Move]:
    """Revealed damaging moves, plus STAB stand-ins while any are hidden."""
    revealed = [m for m in mon.moves.values() if m.category != MoveCategory.STATUS]
    return revealed + (stab_proxies(mon) if len(mon.moves) < 4 else [])


def ko_score(h: Hit, hp_fraction: float) -> float:
    """1 if even the minimum roll knocks out, 0.5 if only the maximum does."""
    if hp_fraction <= 0:
        return 0.0
    return 1.0 if h.low >= hp_fraction else 0.5 if h.high >= hp_fraction else 0.0


def relative(h: Hit, hp_fraction: float) -> float:
    """Expected damage relative to remaining HP, clipped to [0, 1] (1 = 2x remaining)."""
    return min(h.mean / max(hp_fraction, 0.01), 2.0) / 2.0
