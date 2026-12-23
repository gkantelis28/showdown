"""Damage-calculator check on a policy's attacks, applied at play time.

Take the policy's TOP_PAIRS joint actions and play the one DamagePlayer's
scoring rates highest (ties go to the policy's preference). Only attacks aimed
at foes can change: any other slot action, and each slot's Mega flag, must match
the policy's first choice. Measured results: docs/LOSS_ANALYSIS.md.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from poke_env.battle import DoubleBattle, MoveCategory, Target

from showdown_vgc_agent import damage as D, turn_order as T
from showdown_vgc_agent.joint_actions import decode_action
from showdown_vgc_agent.players import DamagePlayer

TOP_PAIRS = 5
# Move turns checked, and how many the check changed (for play.py's summary).
counts = Counter()


class _Scorer:
    KO_BONUS = DamagePlayer.KO_BONUS


def attack(action, mon):
    """(move, target, mega) if this slot action attacks foes, else None."""
    if mon is None or action < 7:
        return None
    moves = list(mon.moves.values())[:4]
    index, target = (action - 7) % 20 // 5, (action - 7) % 5 - 2
    if index >= len(moves):
        return None
    move = moves[index]
    spread = move.target in (Target.ALL_ADJACENT, Target.ALL_ADJACENT_FOES)
    if move.category == MoveCategory.STATUS or not (spread or target in (1, 2)):
        return None
    return move, target, action >= 27


def comparable(pair, first, mons) -> bool:
    """Whether `pair` differs from `first` only in which attack and target."""
    for action, chosen, mon in zip(pair, first, mons):
        a, b = attack(action, mon), attack(chosen, mon)
        if b is None:
            if action != chosen:
                return False
        elif a is None or a[2] != b[2]:
            return False
    return True


def score(battle: DoubleBattle, pair, turn_order: bool = False) -> float:
    """Expected damage and knock-outs of a pair's attacks; call inside filled_stats."""
    total, knocked_out = 0.0, set()
    for pos, action in enumerate(pair):
        mon = battle.active_pokemon[pos]
        found = attack(action, mon)
        if found is None:
            continue
        value, kos = DamagePlayer._score(_Scorer, battle, mon, battle.active_pokemon[1 - pos],
                                         found[0], found[1], battle.opponent_active_pokemon,
                                         knocked_out, 0.0, D)
        if turn_order:
            value = T.adjust(battle, mon, found[0], value, kos - knocked_out)
        total += value
        knocked_out |= kos
    return total


def action_probabilities(policy, observation, mask) -> np.ndarray:
    with torch.no_grad():
        obs_tensor, _ = policy.obs_to_tensor(observation)
        distribution = policy.get_distribution(obs_tensor, action_masks=mask[None, :])
        return distribution.distribution.probs[0].cpu().numpy()


def checked_action(battle: DoubleBattle, probs: np.ndarray, action: int,
                   turn_order: bool = False) -> tuple[int, int]:
    """(joint action to play, number of comparable candidates) for a move turn."""
    pairs = {int(i): [int(a) for a in decode_action(i)]
             for i in np.argsort(-probs)[:TOP_PAIRS] if probs[i] > 0}
    first = [int(a) for a in decode_action(action)]
    options = [i for i, pair in pairs.items() if comparable(pair, first, battle.active_pokemon)]
    counts["move_turns"] += 1
    if len(options) < 2:
        return int(action), len(options)
    extra = {"turn_order": True} if turn_order else {}
    with D.filled_stats(battle):
        # max keeps the earliest (most preferred) option on ties.
        best = max(options, key=lambda i: score(battle, pairs[i], **extra))
    counts["changed"] += best != action
    return best, len(options)
