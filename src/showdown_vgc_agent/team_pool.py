"""Sample opponent teams from the validated pool in teams/pool/.

The pool is produced by `python -m showdown_vgc_agent.ingest_teams`,
which downloads pokepaste teams from the VGCPastes spreadsheet and
records validation results in teams/pool/manifest.csv. Only teams the
validator passed (valid == "yes") are used here.
"""

from __future__ import annotations

import csv
import random

from poke_env.teambuilder import Teambuilder

from showdown_vgc_agent.config import TEAMS_DIR

POOL_DIR = TEAMS_DIR / "pool"
MANIFEST = POOL_DIR / "manifest.csv"


def load_pool_teams() -> list[str]:
    """Export-format text of every pool team that passed validation."""
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"{MANIFEST} not found - run `python -m showdown_vgc_agent.ingest_teams` first."
        )
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        ids = [row["id"] for row in csv.DictReader(f) if row["valid"] == "yes"]
    return [(POOL_DIR / f"{pid}.txt").read_text(encoding="utf-8") for pid in ids]


class RandomPoolTeambuilder(Teambuilder):
    """Yields a uniformly random validated pool team for each new battle."""

    def __init__(self, teams: list[str] | None = None, seed: int | None = None):
        if teams is None:
            teams = load_pool_teams()
        if not teams:
            raise ValueError("Team pool is empty.")
        # Pack once up front; yield_team is called at the start of every battle.
        self._packed = [self.join_team(self.parse_showdown_team(t)) for t in teams]
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._packed)

    def yield_team(self) -> str:
        return self._rng.choice(self._packed)
