import numpy as np
import pytest

from showdown_vgc_agent.joint_actions import joint_mask, decode_action, SLOT_ACTIONS
from showdown_vgc_agent.team_pool import team_split, roster_key


def test_joint_constraints_preserve_legal_targets():
    mask = joint_mask(np.ones(214, dtype=bool)).reshape(47, 47)
    assert not mask[3, 3]  # same switch
    assert not mask[27:, 27:].any()  # double Mega
    assert mask[9, 9]  # both moves may target the same opponent
    assert mask[1, 2] and mask[27, 9]
    assert not mask[0, 0]
    for index in np.flatnonzero(mask.ravel()):
        a, b = decode_action(index)
        assert mask[a, b]


def test_double_forced_switch_with_one_bench():
    slots = np.zeros((2, 107), dtype=bool)
    slots[:, [0, 3]] = True
    actual = {tuple(decode_action(i)) for i in np.flatnonzero(joint_mask(slots))}
    assert actual == {(0, 3), (3, 0)}


def test_wait_state_has_one_noop():
    slots = np.zeros((2, 107), dtype=bool)
    slots[:, 0] = True
    assert np.flatnonzero(joint_mask(slots)).tolist() == [0]


def test_empty_mask_fails_loudly():
    with pytest.raises(ValueError, match="No legal"):
        joint_mask(np.zeros(214))


def test_roster_split_ignores_order_nicknames_and_spreads():
    one = "Pikachu @ Light Ball\nAbility: Static\n- Thunderbolt\n\nIncineroar @ Sitrus Berry\n- Fake Out\n"
    two = "Cat (Incineroar) @ Leftovers\n- Protect\n\nMouse (Pikachu) @ Focus Sash\nEVs: 32 Spe\n- Thunder\n"
    assert roster_key(one) == roster_key(two)
    assert team_split(one) == team_split(two)
