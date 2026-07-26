"""Run a trained model as a Player for evaluation.

Three modes:
  (default)   accept direct challenges (challenge it from the browser)
  --ladder    queue on the local ladder
  --vs NAME   benchmark: N battles against a scripted opponent that plays
              random validated pool teams (same conditions as training)
"""

from __future__ import annotations

import argparse
import asyncio

from poke_env import LocalhostServerConfiguration
from sb3_contrib import MaskablePPO

from showdown_vgc_agent.config import BATTLE_FORMAT, load_team
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
from showdown_vgc_agent.team_pool import RandomPoolTeambuilder


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Path to a saved MaskablePPO model (.zip)")
    parser.add_argument(
        "--team",
        default="sample_team.txt",
        help="Team file name under teams/ (Showdown export format).",
    )
    parser.add_argument("--battles", type=int, default=1)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Queue on the ladder instead of accepting one challenge.",
    )
    parser.add_argument(
        "--vs",
        choices=sorted(OPPONENTS),
        default=None,
        help="Benchmark against this scripted opponent (playing pool teams).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of playing the argmax move.",
    )
    args = parser.parse_args()

    team = load_team(args.team)
    player = PolicyPlayer(
        policy=MaskablePPO.load(args.model_path).policy,
        deterministic=not args.stochastic,
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
    )

    if args.vs:
        opponent = OPPONENTS[args.vs](
            battle_format=BATTLE_FORMAT,
            team=RandomPoolTeambuilder(),
            server_configuration=LocalhostServerConfiguration,
            max_concurrent_battles=1,
        )
        await player.battle_against(opponent, n_battles=args.battles)
    elif args.ladder:
        await player.ladder(args.battles)
    else:
        await player.accept_challenges(None, args.battles)

    win_rate = player.n_won_battles / max(player.n_finished_battles, 1)
    print(
        f"Won {player.n_won_battles} / {player.n_finished_battles} battles "
        f"({win_rate:.1%})."
    )


if __name__ == "__main__":
    asyncio.run(main())
