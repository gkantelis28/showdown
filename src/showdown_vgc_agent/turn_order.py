"""Who moves first, for the play-time check (`play.py --turn-order`).

Two things the damage check ignores:

- An attack is worth less if a foe can knock its user out before it moves, and
  a knock-out is worth more if it lands before that foe moves.
- Tailwind fails while it is already up, and Trick Room used again ends it, so
  block the first always and the second while the room favours us.

Speed covers boosts, Tailwind, paralysis, Choice Scarf and Trick Room; speed
abilities are ignored and foe stats are estimates.
"""
from __future__ import annotations

from poke_env.battle import DoubleBattle, Field, SideCondition, Status

from showdown_vgc_agent import damage as D
from showdown_vgc_agent.joint_actions import SLOT_ACTIONS

# A foe that could knock us out might aim at our partner instead.
TARGET_SHARE = 0.5
# Extra value for knocking a foe out before it gets to move.
PREVENT_BONUS = 0.25


def speed(mon, tailwind: bool) -> float:
    """Effective speed; needs numeric stats (call inside damage.filled_stats)."""
    boost = (mon.boosts or {}).get("spe", 0)
    value = mon.stats["spe"] * ((2 + boost) / 2 if boost >= 0 else 2 / (2 - boost))
    if tailwind:
        value *= 2
    if mon.status == Status.PAR:
        value *= 0.5
    if mon.item == "choicescarf":
        value *= 1.5
    return value


def first_chance(our_priority, our_speed, foe_priority, foe_speed, trick_room) -> float:
    """Chance that we move before the foe."""
    if our_priority != foe_priority:
        return float(our_priority > foe_priority)
    if our_speed == foe_speed:
        return 0.5
    return float((our_speed > foe_speed) != trick_room)


def _speeds(battle: DoubleBattle, mon, foe) -> tuple[float, float]:
    return (speed(mon, SideCondition.TAILWIND in battle.side_conditions),
            speed(foe, SideCondition.TAILWIND in battle.opponent_side_conditions))


def danger(battle: DoubleBattle, mon, move) -> float:
    """0-1: how likely `mon` is knocked out before it can use `move`."""
    worst = 0.0
    trick_room = Field.TRICK_ROOM in battle.fields
    for foe in battle.opponent_active_pokemon:
        if foe is None or foe.fainted:
            continue
        ours, theirs = _speeds(battle, mon, foe)
        for threat in D.threat_moves(foe):
            knock_out = D.ko_score(D.hit(battle, foe, mon, threat), mon.current_hp_fraction)
            if knock_out:
                later = 1 - first_chance(move.priority, ours, threat.priority, theirs, trick_room)
                worst = max(worst, knock_out * later)
    return worst


def adjust(battle: DoubleBattle, mon, move, value: float, knocked_out) -> float:
    """Re-weight one attack's damage score for turn order."""
    trick_room = Field.TRICK_ROOM in battle.fields
    for i in knocked_out:
        foe = battle.opponent_active_pokemon[i]
        ours, theirs = _speeds(battle, mon, foe)
        value += PREVENT_BONUS * first_chance(move.priority, ours, 0, theirs, trick_room)
    return value * (1 - TARGET_SHARE * danger(battle, mon, move)) if value > 0 else value


def wasted_moves(battle: DoubleBattle) -> set[str]:
    """Speed-control moves that would fail or work against us now."""
    wasted = set()
    if SideCondition.TAILWIND in battle.side_conditions:
        wasted.add("tailwind")
    if Field.TRICK_ROOM in battle.fields:
        ours = [m for m in battle.active_pokemon if m is not None and not m.fainted]
        foes = [m for m in battle.opponent_active_pokemon if m is not None and not m.fainted]
        if ours and foes:
            with D.filled_stats(battle):
                mine = sum(speed(m, SideCondition.TAILWIND in battle.side_conditions) for m in ours)
                theirs = sum(speed(m, SideCondition.TAILWIND in battle.opponent_side_conditions)
                             for m in foes)
            if mine / len(ours) < theirs / len(foes):
                wasted.add("trickroom")
    return wasted


def block_wasted(battle: DoubleBattle, mask):
    """Drop wasted speed control from a joint-action mask, unless nothing is left."""
    wasted = wasted_moves(battle)
    if not wasted:
        return mask
    grid = mask.reshape(SLOT_ACTIONS, SLOT_ACTIONS).copy()
    for pos, mon in enumerate(battle.active_pokemon):
        if mon is None:
            continue
        moves = list(mon.moves.values())[:4]
        for action in range(7, SLOT_ACTIONS):
            index = (action - 7) % 20 // 5
            if index < len(moves) and moves[index].id in wasted:
                if pos == 0:
                    grid[action, :] = False
                else:
                    grid[:, action] = False
    return grid.ravel() if grid.any() else mask
