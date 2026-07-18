import logging
from types import SimpleNamespace

import numpy as np
from poke_env.battle import DoubleBattle

from showdown_vgc_agent.config import load_team
from showdown_vgc_agent.envs import (
    OBSERVATION_SIZE,
    VGCDoublesEnv,
    embed_double_battle,
)


def _empty_battle() -> DoubleBattle:
    battle = DoubleBattle(
        battle_tag="battle-gen9championsvgc2026regmb-1",
        username="p1",
        logger=logging.getLogger("test"),
        gen=9,
    )
    battle.player_role = "p1"
    return battle


def test_embed_battle_matches_observation_size():
    battle = _empty_battle()
    embedding = embed_double_battle(battle)
    assert embedding.shape == (OBSERVATION_SIZE,)


def test_load_team_strips_comments():
    team = load_team("regmb_team.txt")
    assert "#" not in team
    assert "Garchomp" in team
    assert "Charizard-Mega-Y" in team


def test_sample_team_loads():
    team = load_team("sample_team.txt")
    assert "Incineroar" in team


def _teampreview_battle(selected=()):
    team = {
        f"p1: mon{i}": SimpleNamespace(selected_in_teampreview=(i in selected))
        for i in range(1, 7)
    }
    return SimpleNamespace(teampreview=True, team=team)


def test_teampreview_accepts_explicit_picks():
    battle = _teampreview_battle()
    order = VGCDoublesEnv.action_to_order(np.array([1, 4]), battle)
    team = list(battle.team.values())
    assert order.first_order.order is team[0]
    assert order.second_order.order is team[3]


def test_teampreview_accepts_premarked_picks():
    # SingleAgentWrapper marks the opponent's picks as selected before the
    # conversion runs; explicit picks must still be honored.
    battle = _teampreview_battle(selected={3, 4})
    order = VGCDoublesEnv.action_to_order(np.array([3, 4]), battle)
    team = list(battle.team.values())
    assert order.first_order.order is team[2]
    assert order.second_order.order is team[3]


def test_teampreview_dedupes_duplicate_picks():
    battle = _teampreview_battle(selected={1, 2})
    order = VGCDoublesEnv.action_to_order(np.array([3, 3]), battle)
    picked = {id(order.first_order.order), id(order.second_order.order)}
    assert len(picked) == 2
    # The replacement must avoid already-selected slots 1-2.
    team = list(battle.team.values())
    assert id(team[0]) not in picked and id(team[1]) not in picked
