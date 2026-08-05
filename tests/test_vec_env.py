"""Tests for the parallel-training plumbing that don't need a server."""

from functools import partial

import cloudpickle
import pytest

from poke_env import LocalhostServerConfiguration

from showdown_vgc_agent.play import wilson_interval
from showdown_vgc_agent.train import DEFAULT_ROLLOUT_STEPS
from showdown_vgc_agent.vec_env import localhost_server, make_env


def test_localhost_server_ports():
    assert localhost_server(8000) is LocalhostServerConfiguration
    other = localhost_server(8003)
    assert other.websocket_url == "ws://localhost:8003/showdown/websocket"
    assert other.authentication_url == LocalhostServerConfiguration.authentication_url


def test_env_factory_is_picklable():
    """SubprocVecEnv uses `spawn`, so the factory crosses a process
    boundary. A closure over a live env or player would fail here rather
    than 40 minutes into a training run."""
    factory = partial(
        make_env,
        team_name="sample_team.txt",
        opponent_name="heuristic",
        opponent_team="pool",
        server_port=8001,
    )
    restored = cloudpickle.loads(cloudpickle.dumps(factory))
    assert restored.keywords["server_port"] == 8001
    assert restored.func is make_env


def test_rollout_size_is_invariant_to_n_envs():
    """--n-envs must buy wall-clock time without changing how many
    gradient updates a given timestep budget receives."""
    for n_envs in (1, 2, 4, 8, 16):
        n_steps = max(DEFAULT_ROLLOUT_STEPS // n_envs, 1)
        assert n_steps * n_envs == DEFAULT_ROLLOUT_STEPS


@pytest.mark.parametrize(
    "wins,n,lo,hi",
    [
        (543, 1000, 0.512, 0.574),
        (202, 400, 0.456, 0.554),
        (0, 0, 0.0, 1.0),
    ],
)
def test_wilson_interval(wins, n, lo, hi):
    got_lo, got_hi = wilson_interval(wins, n)
    assert got_lo == pytest.approx(lo, abs=1e-3)
    assert got_hi == pytest.approx(hi, abs=1e-3)


def test_wilson_interval_narrows_with_n():
    """The whole point of the faster benchmark: n=400 cannot resolve the
    ~5-point differences these experiments produce, n=1000 can."""
    width = lambda w, n: (lambda b: b[1] - b[0])(wilson_interval(w, n))
    assert width(200, 400) > 0.09
    assert width(500, 1000) < 0.07
