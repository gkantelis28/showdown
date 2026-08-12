"""The parse-message guard that keeps a 7.5-hour run alive."""

import logging

import pytest
from poke_env.battle.abstract_battle import AbstractBattle

from showdown_vgc_agent.patches import apply_poke_env_patches
from showdown_vgc_agent.team_pool import RandomPoolTeambuilder
from showdown_vgc_agent.vec_env import build_team


def _battle():
    from poke_env.battle import DoubleBattle

    battle = DoubleBattle(
        battle_tag="battle-gen9vgc-1",
        username="p1",
        logger=logging.getLogger("test"),
        gen=9,
    )
    battle.player_role = "p1"
    return battle


# The exact message that killed the seed-variance run at 2.02M steps: a
# move called *by* Round, whose actor has no Round recorded on it, so
# `mon.moves[...]` raises. Verified to raise KeyError('round') against an
# unpatched poke-env - a guard test that passes either way is worthless.
CRASHING_MESSAGE = [
    "",
    "move",
    "p2a: Ninetales",
    "Hyper Voice",
    "p1a: Garchomp",
    "[from] move: Round",
]


def test_key_error_in_parse_message_is_survivable():
    """A 2.5M-step run is ~250k battles, so a one-in-a-million parse
    failure is a certainty, not a hypothetical. This one cost 7.5 hours:
    the exception surfaces in the websocket handler thread, where
    strict=False does not reach, and the process hung rather than raised
    so save-on-exit never fired either. Only the checkpoints survived."""
    apply_poke_env_patches()
    _battle().parse_message(CRASHING_MESSAGE)


def test_other_exceptions_still_propagate():
    """The guard is deliberately narrow - swallowing everything would hide
    real bugs behind a warning for hours at a time."""
    apply_poke_env_patches()
    battle = _battle()
    with pytest.raises(Exception):
        battle.parse_message(None)


def test_patch_is_idempotent():
    """Applied in every spawned worker, and in play.py, so double
    application must not stack wrappers."""
    apply_poke_env_patches()
    first = AbstractBattle.parse_message
    apply_poke_env_patches()
    assert AbstractBattle.parse_message is first


# --- pool teams ------------------------------------------------------


def test_build_team_returns_a_pool_teambuilder():
    """Varying our own six is what makes the team-preview pick depend on
    the matchup instead of collapsing to one best-four."""
    assert isinstance(build_team("pool"), RandomPoolTeambuilder)


def test_build_team_still_loads_a_fixed_file():
    team = build_team("sample_team.txt")
    assert isinstance(team, str) and "Ability:" in team


def test_pool_teambuilder_varies_between_battles():
    pool = build_team("pool")
    drawn = {pool.yield_team() for _ in range(30)}
    assert len(drawn) > 1, "a pool that yields one team is a fixed team"
