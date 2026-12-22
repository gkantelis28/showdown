"""Sample opponent teams from the validated pool in teams/pool/.

The pool is produced by `python -m showdown_vgc_agent.ingest_teams`,
which downloads pokepaste teams from the VGCPastes spreadsheet and
records validation results in teams/pool/manifest.csv. Only teams the
validator passed (valid == "yes") are used here.
"""

from __future__ import annotations

import csv
import hashlib
import random

from poke_env.teambuilder import Teambuilder
from poke_env.data import to_id_str

from showdown_vgc_agent.config import TEAMS_DIR, BATTLE_FORMAT, TEAM_SOURCE

POOL_DIR = TEAMS_DIR / "pool"
MANIFEST = POOL_DIR / "manifest.csv"


def roster_key(text: str) -> str:
    """Group roster variants together so the same six cannot leak across splits."""
    mons = Teambuilder.parse_showdown_team(text)
    return "|".join(sorted(to_id_str(m.species or m.nickname) for m in mons))


def team_split(text: str) -> str:
    digest = hashlib.sha256(roster_key(text).encode()).hexdigest()
    return "eval" if int(digest[:8], 16) % 5 == 0 else "train"


def load_pool_records(split: str = "train") -> list[tuple[str, str]]:
    """Export-format text of every pool team that passed validation."""
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"{MANIFEST} not found - run `python -m showdown_vgc_agent.ingest_teams` first."
        )
    if split not in {"train", "eval", "all"}:
        raise ValueError(f"Unknown pool split: {split}")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["valid"] == "yes"]
    if any(row.get("format") != BATTLE_FORMAT for row in rows):
        raise ValueError("Pool validation is stale; run ingest_teams for the current format.")
    records, seen = [], set()
    # Prefer current-regulation provenance when identical exports recur.
    rows.sort(key=lambda r: (r.get("source") != TEAM_SOURCE, r["id"]))
    for row in rows:
        text = (POOL_DIR / f'{row["id"]}.txt').read_text(encoding="utf-8")
        packed = Teambuilder.join_team(Teambuilder.parse_showdown_team(text))
        if packed in seen or (split != "all" and team_split(text) != split):
            continue
        seen.add(packed)
        records.append((text, row.get("source", "Champions M-B")))
    return records


def load_pool_teams(split: str = "train") -> list[str]:
    return [text for text, _ in load_pool_records(split)]


class RandomPoolTeambuilder(Teambuilder):
    """Sample within regulation source groups, favoring current teams 80/20."""

    def __init__(self, teams: list[str] | None = None, seed: int | None = None,
                 split: str = "train", current_weight: float = 0.8):
        self._current = None
        self._legacy = None
        if not 0 <= current_weight <= 1:
            raise ValueError("current_weight must be between zero and one")
        self._current_weight = current_weight
        if teams is None:
            records = load_pool_records(split)
            teams = [text for text, _ in records]
            self._current = [i for i, (_, source) in enumerate(records) if source == TEAM_SOURCE]
            self._legacy = [i for i, (_, source) in enumerate(records) if source != TEAM_SOURCE]
        if not teams:
            raise ValueError("Team pool is empty.")
        # Pack once up front; yield_team is called at the start of every battle.
        self._packed = [self.join_team(self.parse_showdown_team(t)) for t in teams]
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._packed)

    def yield_team(self) -> str:
        if self._current and self._legacy:
            group = self._current if self._rng.random() < self._current_weight else self._legacy
            return self._packed[self._rng.choice(group)]
        return self._rng.choice(self._packed)
