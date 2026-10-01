import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEAMS_DIR = REPO_ROOT / "teams"

# Target format: "[Gen 9 Champions] VGC 2026 Reg M-C" (champions mod:
# Mega Evolution enabled, Terastallization disabled). Regulations rotate
# periodically - check the Showdown ladder list and update this (or
# override via the SVA_BATTLE_FORMAT env var) when it does.
BATTLE_FORMAT = os.environ.get("SVA_BATTLE_FORMAT", "gen9championsvgc2026regmc")


def load_team(name: str) -> str:
    """Read a Showdown export-format team file from teams/<name>.

    Lines starting with '#' are treated as comments and stripped (the
    export format itself has no comment syntax, so a leading comment
    block would otherwise be parsed as an extra team member).
    """
    path = TEAMS_DIR / name
    lines = [line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")]
    return "\n".join(lines).strip() + "\n"
