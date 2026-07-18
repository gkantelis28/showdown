"""Evaluate a trained model's win rate against a scripted opponent."""

from __future__ import annotations

import argparse
import asyncio

from poke_env import LocalhostServerConfiguration

from showdown_vgc_agent.agent import TrainedAgentPlayer
from showdown_vgc_agent.config import BATTLE_FORMAT, DEFAULT_TEAM, load_team
from showdown_vgc_agent.train import SCRIPTED_OPPONENTS


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Path to a saved MaskablePPO model (.zip)")
    parser.add_argument("--opponent", choices=sorted(SCRIPTED_OPPONENTS), default="max_damage")
    parser.add_argument("--battles", type=int, default=50)
    parser.add_argument(
        "--team",
        default=DEFAULT_TEAM,
        help="Team file name under teams/ (Showdown export format).",
    )
    args = parser.parse_args()

    team = load_team(args.team)
    kwargs = dict(
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
        accept_open_team_sheet=True,
    )
    agent = TrainedAgentPlayer(model_path=args.model_path, **kwargs)
    opponent = SCRIPTED_OPPONENTS[args.opponent](**kwargs)

    await agent.battle_against(opponent, n_battles=args.battles)
    win_rate = agent.n_won_battles / max(agent.n_finished_battles, 1)
    print(
        f"vs {args.opponent}: won {agent.n_won_battles}/{agent.n_finished_battles} "
        f"({win_rate:.1%})"
    )


if __name__ == "__main__":
    asyncio.run(main())
