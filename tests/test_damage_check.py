from types import SimpleNamespace

import numpy as np
from poke_env.battle import Move

from showdown_vgc_agent import damage_check as C

# Slot actions are 7 + 5 * move_index + (target + 2); +20 means Mega.
MOVES = ("closecombat", "rockslide", "protect", "ironhead")
CC_FOE1, CC_FOE2, ROCKSLIDE, PROTECT, HEAD_FOE1 = 10, 11, 14, 19, 25
SWITCH = 3


def mon():
    return SimpleNamespace(moves={name: Move(name, gen=9) for name in MOVES})


def pair_action(a, b):
    return a * 47 + b


def test_only_foe_attacks_are_adjustable():
    user = mon()
    assert C.attack(CC_FOE1, user)[1] == 1
    assert C.attack(ROCKSLIDE, user) is not None
    assert C.attack(CC_FOE1 + 20, user)[2] is True
    assert C.attack(PROTECT, user) is None
    assert C.attack(SWITCH, user) is None
    assert C.attack(8, user) is None  # aimed at the partner


def test_comparable_keeps_other_actions_and_mega():
    mons = [mon(), mon()]
    first = [CC_FOE1, PROTECT]
    assert C.comparable([CC_FOE2, PROTECT], first, mons)
    assert not C.comparable([CC_FOE2, HEAD_FOE1], first, mons)  # drops Protect
    assert not C.comparable([PROTECT, PROTECT], first, mons)  # drops the attack
    assert not C.comparable([CC_FOE2 + 20, PROTECT], first, mons)  # adds Mega


def test_checked_action_takes_best_scoring_candidate(monkeypatch):
    battle = SimpleNamespace(active_pokemon=[mon(), mon()], team={}, opponent_team={})
    first, better, other = (pair_action(a, PROTECT) for a in (CC_FOE1, CC_FOE2, SWITCH))
    probs = np.zeros(47 * 47)
    probs[[first, better, other]] = 0.6, 0.3, 0.1
    values = {CC_FOE1: 0.2, CC_FOE2: 0.9, SWITCH: 5.0}
    monkeypatch.setattr(C, "score", lambda _, pair: values[pair[0]])
    assert C.checked_action(battle, probs, first) == (better, 2)
    monkeypatch.setattr(C, "score", lambda _, pair: 1.0)
    assert C.checked_action(battle, probs, first) == (first, 2)
