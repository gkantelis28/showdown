import logging
import numpy as np
from gymnasium.spaces import Discrete
from poke_env.battle import DoubleBattle, Pokemon

from showdown_vgc_agent.envs import VGCDoublesEnv, embed_double_battle
from showdown_vgc_agent.joint_actions import N_ACTIONS, joint_mask, decode_action
from showdown_vgc_agent.players import PolicyPlayer


def preview_battle():
    battle = DoubleBattle("battle-preview-1", "p1", logging.getLogger("test"), gen=9)
    battle.player_role = "p1"
    battle._teampreview = True
    for species in ["pikachu", "incineroar", "pelipper", "garchomp", "rillaboom", "kingambit"]:
        battle._team[f"p1: {species}"] = Pokemon(gen=9, species=species)
    return battle


def test_preview_can_choose_first_slots_and_excludes_previous_picks():
    battle = preview_battle()
    before = embed_double_battle(battle)
    order = VGCDoublesEnv.action_to_order(np.array([1, 2]), battle)
    assert order.first_order.order is list(battle.team.values())[0]
    for mon in list(battle.team.values())[:2]:
        mon._selected_in_teampreview = True
    choices = [decode_action(i) for i in np.flatnonzero(joint_mask(VGCDoublesEnv.get_action_mask(battle)))]
    assert all(a not in (1, 2) and b not in (1, 2) and a != b for a, b in choices)
    assert not np.array_equal(before, embed_double_battle(battle))


def test_policy_preview_returns_four_distinct_picks_and_restores_flags():
    class FirstLegal:
        action_space = Discrete(N_ACTIONS)

        def predict(self, observation, deterministic, action_masks):
            return np.flatnonzero(action_masks)[0], None

    player = PolicyPlayer(policy=FirstLegal(), battle_format="gen9championsvgc2026regmc", start_listening=False)
    battle = preview_battle()
    assert player.teampreview(battle) == "/team 1234"
    assert not any(mon.selected_in_teampreview for mon in battle.team.values())
