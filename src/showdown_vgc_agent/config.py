import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEAMS_DIR = REPO_ROOT / "teams"

# VGC 2026 Regulation M-B, played in Pokemon Champions - the current
# regulation as of July 2026 (Showdown name: "[Gen 9 Champions] VGC 2026
# Reg M-B"). Regulations rotate every couple of months; check the Showdown
# ladder list and update this (or override via SVA_BATTLE_FORMAT) when the
# next one lands.
BATTLE_FORMAT = os.environ.get("SVA_BATTLE_FORMAT", "gen9championsvgc2026regmb")
DEFAULT_TEAM = os.environ.get("SVA_TEAM", "regmb_team.txt")


def load_team(name: str) -> str:
    """Read a Showdown export-format team file from teams/<name>.

    Lines starting with '#' are stripped: Showdown's export format has no
    comment syntax, and poke-env's teambuilder would otherwise parse a
    leading comment as a Pokemon's name.
    """
    path = TEAMS_DIR / name
    lines = path.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))
