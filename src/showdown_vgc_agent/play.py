"""Run a trained model as a Player, either against the local ladder or a
single scripted opponent, for evaluation.
"""

from __future__ import annotations

import argparse
import asyncio

from poke_env import LocalhostServerConfiguration

from showdown_vgc_agent.agent import TrainedAgentPlayer
from showdown_vgc_agent.config import BATTLE_FORMAT, DEFAULT_TEAM, load_team


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Path to a saved MaskablePPO model (.zip)")
    parser.add_argument(
        "--team",
        default=DEFAULT_TEAM,
        help="Team file name under teams/ (Showdown export format).",
    )
    parser.add_argument("--battles", type=int, default=1)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Queue on the ladder instead of accepting one challenge.",
    )
    args = parser.parse_args()

    team = load_team(args.team)
    player = TrainedAgentPlayer(
        model_path=args.model_path,
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
        accept_open_team_sheet=True,
    )

    if args.ladder:
        await player.ladder(args.battles)
    else:
        await player.accept_challenges(None, args.battles)

    print(f"Won {player.n_won_battles} / {player.n_finished_battles} battles.")


if __name__ == "__main__":
    asyncio.run(main())
