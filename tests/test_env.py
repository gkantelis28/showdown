import logging

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from poke_env.battle import DoubleBattle

from showdown_vgc_agent.config import load_team
from showdown_vgc_agent.envs import (
    ABILITY_OFFSET,
    ITEM_OFFSET,
    OBSERVATION_SIZE,
    embed_double_battle,
)
from showdown_vgc_agent.features import VGCFeaturesExtractor
from showdown_vgc_agent.team_pool import MANIFEST, RandomPoolTeambuilder
from showdown_vgc_agent.vocab import ABILITY_TO_IDX, ITEM_TO_IDX, N_ABILITIES, N_ITEMS


def _empty_battle() -> DoubleBattle:
    battle = DoubleBattle(
        battle_tag="battle-gen9vgc-1",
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
    assert np.isfinite(embedding).all()
    # Nothing revealed on an empty battle -> all item/ability indices are 0.
    assert (embedding[ITEM_OFFSET:] == 0).all()


def test_vocab_reserves_zero_for_unknown():
    # Index 0 is the shared "unknown / none" slot; real entries start at 1.
    assert min(ITEM_TO_IDX.values()) == 1
    assert min(ABILITY_TO_IDX.values()) == 1
    assert N_ITEMS == len(ITEM_TO_IDX) + 1
    assert N_ABILITIES == len(ABILITY_TO_IDX) + 1


def test_feature_extractor_forward_shapes():
    space = Box(low=0, high=max(N_ITEMS, N_ABILITIES), shape=(OBSERVATION_SIZE,), dtype=np.float32)
    fx = VGCFeaturesExtractor(space)
    batch = torch.zeros(3, OBSERVATION_SIZE)
    batch[:, ITEM_OFFSET] = ITEM_TO_IDX["choiceband"]
    batch[:, ABILITY_OFFSET] = ABILITY_TO_IDX["intimidate"]
    out = fx(batch)
    assert out.shape == (3, fx.features_dim)
    assert torch.isfinite(out).all()


def test_sample_team_loads():
    team = load_team("sample_team.txt")
    assert "Incineroar" in team


@pytest.mark.skipif(not MANIFEST.exists(), reason="team pool not ingested")
def test_pool_teambuilder_yields_packed_teams():
    tb = RandomPoolTeambuilder(seed=123)
    assert len(tb) > 500
    packed = tb.yield_team()
    # Packed format: 6 mons separated by ']'
    assert packed.count("]") == 5
    # Deterministic under the same seed
    assert RandomPoolTeambuilder(seed=123).yield_team() == packed
