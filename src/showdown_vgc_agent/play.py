"""Run a trained model as a Player for evaluation.

Three modes:
  (default)   accept direct challenges (challenge it from the browser)
  --ladder    queue on the local ladder
  --vs NAME   benchmark: N battles against a scripted opponent that plays
              random validated pool teams (same conditions as training)

The benchmark is the only cross-phase yardstick in this project, since
training-time win rates aren't comparable between opponents (and sit near
50% under self-play). Two things make it usable for that:

- **Concurrency.** Battles are almost entirely websocket latency, so
  `--concurrency` runs several at once; n=1000 costs about what n=100 used
  to. That matters because ±10% at n=100 cannot resolve the ~6-point
  differences these experiments actually produce.
- **A seeded opponent-team sequence.** `--seed` fixes which pool teams the
  opponent draws, so two models face the same matchups instead of two
  independent draws, and the team-draw component of the variance cancels
  out of the comparison. Only the teams are paired - Showdown's own RNG
  (damage rolls, crits, speed ties) is server-side and still unseeded.
"""

from __future__ import annotations

import argparse
import asyncio
import math

from sb3_contrib import MaskablePPO

from showdown_vgc_agent.config import BATTLE_FORMAT
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
from showdown_vgc_agent.team_pool import RandomPoolTeambuilder
from showdown_vgc_agent.patches import apply_poke_env_patches
from showdown_vgc_agent.vec_env import build_team, localhost_server


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a win rate.

    Wilson rather than the normal approximation because it stays sane at
    the small n and near-0/1 rates this benchmark can produce.
    """
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Path to a saved MaskablePPO model (.zip)")
    parser.add_argument(
        "--team",
        default="sample_team.txt",
        help='Team file name under teams/, or "pool" to draw a fresh '
        "validated team every battle. Match this to how the model was "
        "trained: a pool-trained policy benchmarked on one fixed team is "
        "not being measured at the task it learned.",
    )
    parser.add_argument("--battles", type=int, default=1)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Battles to run at once (default 8). Battles are latency-bound, "
        "so this is close to a linear speedup on the benchmark.",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=8000,
        help="Showdown server port (default 8000). Both sides of a benchmark "
        "have to share a server, so use this to run several benchmarks at "
        "once on different servers rather than to split one.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for the opponent's pool-team draw (default 0), so that "
        "two models are benchmarked against the same sequence of teams. "
        "Pass a different value for an independent sample.",
    )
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

    apply_poke_env_patches()
    team = build_team(args.team)
    server = localhost_server(args.server_port)
    player = PolicyPlayer(
        policy=MaskablePPO.load(args.model_path).policy,
        deterministic=not args.stochastic,
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=server,
        max_concurrent_battles=args.concurrency,
    )

    if args.vs:
        opponent = OPPONENTS[args.vs](
            battle_format=BATTLE_FORMAT,
            team=RandomPoolTeambuilder(seed=args.seed),
            server_configuration=server,
            max_concurrent_battles=args.concurrency,
        )
        await player.battle_against(opponent, n_battles=args.battles)
    elif args.ladder:
        await player.ladder(args.battles)
    else:
        await player.accept_challenges(None, args.battles)

    finished = player.n_finished_battles
    won = player.n_won_battles
    win_rate = won / max(finished, 1)
    lo, hi = wilson_interval(won, finished)
    print(
        f"Won {won} / {finished} battles ({win_rate:.1%}, "
        f"95% CI {lo:.1%}-{hi:.1%})."
    )


if __name__ == "__main__":
    asyncio.run(main())
