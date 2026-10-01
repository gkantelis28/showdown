import logging

import numpy as np
import pytest
from poke_env.battle import DoubleBattle

from showdown_vgc_agent.envs import VGCDoublesEnv
from showdown_vgc_agent.joint_actions import decode_action, joint_mask
from showdown_vgc_agent.patches import apply_poke_env_patches


@pytest.mark.parametrize("species,target,expected", [
    ("Mudsdale", "self", {"/choose move curse, pass"}),
    ("Gengar", "normal", {"/choose move curse -2, pass", "/choose move curse 1, pass"}),
])
def test_curse_mask_and_orders_follow_live_request(species, target, expected):
    apply_poke_env_patches()
    battle = DoubleBattle("battle-target-regression", "p1", logging.getLogger("test"), gen=9)
    battle.parse_request({
        "active": [{"moves": [{"move": "Curse", "id": "curse", "pp": 8,
                               "maxpp": 8, "target": target}]}, {"moves": []}],
        "side": {"pokemon": [
            {"ident": f"p1: {species}", "details": f"{species}, L50", "condition": "100/100",
             "active": True, "stats": {}, "moves": ["curse"], "baseAbility": "", "item": ""},
            {"ident": "p1: Sylveon", "details": "Sylveon, L50", "condition": "0 fnt",
             "active": True, "stats": {}, "moves": ["protect"], "baseAbility": "", "item": ""},
        ]},
    })
    battle.parse_message(["", "switch", "p2a: Volcarona", "Volcarona, L50", "100/100"])
    choices = np.flatnonzero(joint_mask(VGCDoublesEnv.get_action_mask(battle)))
    orders = {VGCDoublesEnv.action_to_order(decode_action(a), battle).message for a in choices}
    assert orders == expected
    # A fresh request can change contextual targeting; do not retain an old
    # target when the simulator provides an updated one.
    mon = battle.active_pokemon[0]
    moves = mon.available_moves_from_request({"moves": [{"id": "curse", "target": "self"}]})
    assert battle.get_possible_showdown_targets(moves[0], mon) == [0]
