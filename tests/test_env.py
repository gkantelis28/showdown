import logging

from poke_env.battle import DoubleBattle

from showdown_vgc_agent.config import load_team
from showdown_vgc_agent.envs import OBSERVATION_SIZE, embed_double_battle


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
