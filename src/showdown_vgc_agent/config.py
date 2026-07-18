import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEAMS_DIR = REPO_ROOT / "teams"

# Current VGC doubles regulation on Showdown. Rotates periodically -
# check https://www.smogon.com/formats/ or the Showdown ladder list and
# update this (or override via the SVA_BATTLE_FORMAT env var) when it does.
BATTLE_FORMAT = os.environ.get("SVA_BATTLE_FORMAT", "gen9vgc2025regi")


def load_team(name: str) -> str:
    """Read a Showdown export-format team file from teams/<name>."""
    path = TEAMS_DIR / name
    return path.read_text()
