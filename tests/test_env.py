import logging

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from poke_env.battle import DoubleBattle

from poke_env.battle import Move

from showdown_vgc_agent.config import load_team
from showdown_vgc_agent.envs import (
    ABILITY_OFFSET,
    ITEM_OFFSET,
    MOVE_OFFSET,
    OBSERVATION_SIZE,
    embed_double_battle,
)
from showdown_vgc_agent.features import VGCFeaturesExtractor
from showdown_vgc_agent.team_pool import MANIFEST, RandomPoolTeambuilder
from showdown_vgc_agent.vocab import (
    ABILITY_TO_IDX,
    ITEM_TO_IDX,
    MOVE_TO_IDX,
    N_ABILITIES,
    N_ITEMS,
    N_MOVES,
    boost_vector,
    move_index,
    move_properties,
)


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
    assert min(MOVE_TO_IDX.values()) == 1
    assert N_ITEMS == len(ITEM_TO_IDX) + 1
    assert N_ABILITIES == len(ABILITY_TO_IDX) + 1
    assert N_MOVES == len(MOVE_TO_IDX) + 1


# The v3 regression in one test: these eight moves decide most VGC turns
# and every one of them encoded to the identical (0, 1, 0, 0) vector,
# because status moves have no base power and were given no identity.
COLLAPSED_IN_V3 = [
    "protect",
    "helpinghand",
    "wideguard",
    "banefulbunker",
    "partingshot",
    "trickroom",
    "tailwind",
    "followme",
]


def test_status_moves_are_distinguishable():
    encodings = {
        name: (move_index(Move(name, gen=9)), tuple(move_properties(Move(name, gen=9))))
        for name in COLLAPSED_IN_V3
    }
    assert len(set(encodings.values())) == len(COLLAPSED_IN_V3), (
        "status moves collapsed to a shared encoding again: " f"{encodings}"
    )


def test_move_properties_capture_doubles_tactics():
    protect = move_properties(Move("protect", gen=9))
    heat_wave = move_properties(Move("heatwave", gen=9))
    earthquake = move_properties(Move("earthquake", gen=9))
    fake_out = move_properties(Move("fakeout", gen=9))
    flare_blitz = move_properties(Move("flareblitz", gen=9))
    # [bp, acc, phys, spec, status, priority, spread, hits_ally, is_protect, pp]
    assert protect[4] == 1.0 and protect[8] == 1.0  # status, protect move
    assert heat_wave[6] == 1.0 and heat_wave[7] == 0.0  # spread, spares ally
    assert earthquake[6] == 1.0 and earthquake[7] == 1.0  # spread, hits ally
    assert flare_blitz[6] == 0.0  # single target
    assert fake_out[5] > flare_blitz[5]  # +3 priority beats 0
    assert all(0.0 <= x <= 1.0 for x in protect + heat_wave + fake_out)


def test_boost_vector_centres_neutral_at_half():
    class _Mon:
        boosts = {"atk": -1, "spe": 2}

    vector = boost_vector(_Mon())
    assert vector[0] == pytest.approx(5 / 12)  # atk -1
    assert vector[4] == pytest.approx(8 / 12)  # spe +2
    assert vector[1] == pytest.approx(0.5)  # untouched def is neutral
    assert boost_vector(None) == [0.5] * len(vector)


def test_feature_extractor_forward_shapes():
    space = Box(
        low=0, high=max(N_ITEMS, N_ABILITIES, N_MOVES), shape=(OBSERVATION_SIZE,), dtype=np.float32
    )
    fx = VGCFeaturesExtractor(space)
    batch = torch.zeros(3, OBSERVATION_SIZE)
    batch[:, ITEM_OFFSET] = ITEM_TO_IDX["choiceband"]
    batch[:, ABILITY_OFFSET] = ABILITY_TO_IDX["intimidate"]
    batch[:, MOVE_OFFSET] = MOVE_TO_IDX["protect"]
    out = fx(batch)
    assert out.shape == (3, fx.features_dim)
    assert torch.isfinite(out).all()


def test_feature_extractor_separates_moves():
    """Two observations differing only in a move index must differ."""
    space = Box(low=0, high=N_MOVES, shape=(OBSERVATION_SIZE,), dtype=np.float32)
    fx = VGCFeaturesExtractor(space)
    batch = torch.zeros(2, OBSERVATION_SIZE)
    batch[0, MOVE_OFFSET] = MOVE_TO_IDX["protect"]
    batch[1, MOVE_OFFSET] = MOVE_TO_IDX["trickroom"]
    out = fx(batch)
    assert not torch.allclose(out[0], out[1])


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
