import pytest
import torch
from gymnasium.spaces import Box

from showdown_vgc_agent.carry_over import raise_bounds, widen
from showdown_vgc_agent.config import BATTLE_FORMAT
from showdown_vgc_agent.envs import VGCDoublesEnv


def test_widen_copies_unknown_row_and_pads_optimizer():
    weight = torch.arange(6.0).reshape(3, 2)
    params = {"policy": {"features_extractor.item_embedding.weight": weight.clone(),
                         "other.weight": torch.ones(3, 3)},
              "policy.optimizer": {"state": {0: {"exp_avg": torch.ones(3, 2),
                                                 "exp_avg_sq": torch.ones(3, 2)}}}}
    assert widen(params, {"item_embedding": 5}) == {"item_embedding": (3, 5)}
    grown = params["policy"]["features_extractor.item_embedding.weight"]
    assert torch.equal(grown[:3], weight)
    assert torch.equal(grown[3:], weight[:1].expand(2, -1))
    assert params["policy"]["other.weight"].shape == (3, 3)
    moment = params["policy.optimizer"]["state"][0]["exp_avg"]
    assert moment.shape == (5, 2) and moment[3:].abs().sum() == 0


def test_widen_refuses_to_shrink():
    params = {"policy": {"x.move_embedding.weight": torch.zeros(4, 2)}}
    with pytest.raises(ValueError):
        widen(params, {"move_embedding": 3})


def test_raised_bounds_match_the_environment():
    env = VGCDoublesEnv(battle_format=BATTLE_FORMAT, start_listening=False)
    expected = next(iter(env.observation_spaces.values()))
    expected = getattr(expected, "spaces", {}).get("observation", expected)
    stale = Box(low=expected.low.copy(), high=expected.high.copy(), dtype=expected.dtype)
    stale.high[stale.high > 1] -= 1
    assert stale != expected
    raise_bounds(stale)
    assert stale == expected
