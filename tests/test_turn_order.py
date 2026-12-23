from types import SimpleNamespace

import numpy as np
import pytest
from poke_env.battle import Field, Move, SideCondition, Status

from showdown_vgc_agent import turn_order as T


def mon(spe, moves=("protect",), **extra):
    fields = dict(stats={"spe": spe}, boosts={}, status=None, item=None, fainted=False)
    fields.update(extra)
    return SimpleNamespace(moves={name: Move(name, gen=9) for name in moves}, **fields)


def test_speed_modifiers():
    assert T.speed(mon(100), False) == 100
    assert T.speed(mon(100), True) == 200
    assert T.speed(mon(100, boosts={"spe": -1}), False) == pytest.approx(100 * 2 / 3)
    assert T.speed(mon(100, status=Status.PAR, item="choicescarf"), False) == 75


def test_priority_beats_speed_and_trick_room_reverses_speed():
    assert T.first_chance(1, 10, 0, 200, False) == 1
    assert T.first_chance(0, 200, 0, 100, False) == 1
    assert T.first_chance(0, 200, 0, 100, True) == 0
    assert T.first_chance(0, 100, 0, 100, True) == 0.5


def battle(own, foes, tailwind=False, trick_room=False):
    return SimpleNamespace(
        active_pokemon=own, opponent_active_pokemon=foes, team={}, opponent_team={},
        side_conditions={SideCondition.TAILWIND: 1} if tailwind else {},
        opponent_side_conditions={}, fields={Field.TRICK_ROOM: 1} if trick_room else {})


def test_wasted_speed_control():
    fast, slow = mon(200), mon(50)
    assert T.wasted_moves(battle([fast], [slow])) == set()
    assert T.wasted_moves(battle([fast], [slow], tailwind=True)) == {"tailwind"}
    # The room helps our slower side: using Trick Room again would end it.
    assert T.wasted_moves(battle([slow], [fast], trick_room=True)) == {"trickroom"}
    # It helps the foe, so reversing it stays allowed.
    assert T.wasted_moves(battle([fast], [slow], trick_room=True)) == set()


def test_block_wasted_removes_only_that_move_and_slot():
    user = mon(100, moves=("tailwind", "protect"))
    state = battle([user, mon(100)], [mon(50)], tailwind=True)
    mask = np.ones(47 * 47, dtype=bool)
    grid = T.block_wasted(state, mask).reshape(47, 47)
    assert not grid[9].any()  # slot 0, Tailwind
    assert grid[14].all()  # slot 0, Protect
    assert grid[14, 9]  # slot 1 has no Tailwind, so its first move stays
    only_tailwind = np.zeros(47 * 47, dtype=bool)
    only_tailwind[9 * 47] = True
    assert T.block_wasted(state, only_tailwind).sum() == 1
