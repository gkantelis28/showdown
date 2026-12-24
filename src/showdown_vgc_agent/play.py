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
import json
import os
from pathlib import Path

from sb3_contrib import MaskablePPO

from poke_env.ps_client import AccountConfiguration
from poke_env.ps_client.server_configuration import ShowdownServerConfiguration

from showdown_vgc_agent.config import BATTLE_FORMAT
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
from showdown_vgc_agent.search_player import SearchPlayer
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
        default="pool:eval",
        help='Team file name under teams/, or "pool" to draw a fresh '
        "validated team every battle. Match this to how the model was "
        "trained: a pool-trained policy benchmarked on one fixed team is "
        "not being measured at the task it learned.",
    )
    parser.add_argument("--battles", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=None,
                        help="Benchmark wall-clock limit in seconds (default: max(120, battles * 30))")
    parser.add_argument("--opponent-team", default="pool:eval")
    parser.add_argument("--report", help="Write machine-readable benchmark results to JSON")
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
        "--vs-model",
        default=None,
        help="Benchmark against another saved policy (head-to-head) instead "
        "of a scripted opponent. Observation versions may differ.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of playing the argmax move.",
    )
    parser.add_argument(
        "--opponent-stochastic",
        action="store_true",
        help="With --vs-model: the opponent samples instead of playing its argmax.",
    )
    parser.add_argument(
        "--damage-check",
        action="store_true",
        help="Let the damage calculator pick among the model's five favorite "
        "move pairs (attack and target only). Applies to model_path, not the opponent.",
    )
    parser.add_argument(
        "--turn-order",
        action="store_true",
        help="--damage-check, also weighing who moves first and blocking wasted "
        "Tailwind and Trick Room.",
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="Play move turns with the two-turn search (search/); one battle at a time.",
    )
    parser.add_argument("--search-ms", type=int, default=8000,
                        help="Thinking time per turn for --search (default 8000).")
    parser.add_argument(
        "--memory",
        default=None,
        help="With --search: file of what past opponents showed, read for set guesses and "
        "added to after each battle (default models/play/seen_sets.jsonl with --public).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="With --ladder: the real Showdown ladder. Needs --registered-bot and the "
        "SHOWDOWN_USERNAME and SHOWDOWN_PASSWORD environment variables.",
    )
    parser.add_argument(
        "--registered-bot",
        action="store_true",
        help="Confirms Showdown staff have registered this account as a bot "
        "(mandatory there: in chat, /ht > Something else > I want to register my bot).",
    )
    parser.add_argument(
        "--replays",
        default=None,
        help="Folder for HTML replays (default models/play/replays when you challenge "
        "or ladder; off for benchmarks).",
    )
    args = parser.parse_args()
    if args.replays is None and not (args.vs or args.vs_model):
        args.replays = "models/play/replays"
    if args.vs and args.vs_model:
        parser.error("choose --vs or --vs-model, not both")
    if args.battles < 1 or args.concurrency < 1:
        parser.error("battles and concurrency must be positive")
    if args.public:
        if not args.ladder or args.vs or args.vs_model:
            parser.error("--public is only for --ladder")
        if not args.registered_bot:
            parser.error("Showdown bans unregistered bots. Register the account first "
                         "(/ht in chat), then pass --registered-bot.")
        if not (os.environ.get("SHOWDOWN_USERNAME") and os.environ.get("SHOWDOWN_PASSWORD")):
            parser.error("set SHOWDOWN_USERNAME and SHOWDOWN_PASSWORD")
    if args.search or args.public:
        args.concurrency = 1
    if args.memory is None and args.public:
        args.memory = "models/play/seen_sets.jsonl"

    apply_poke_env_patches()
    # Offset from the opponent's seed: sharing it would hand both sides
    # the same sequence and turn every benchmark battle into a mirror.
    team = build_team(args.team, seed=args.seed + 10_000)
    server = localhost_server(args.server_port)
    player_class, extra = PolicyPlayer, {}
    if args.search:
        player_class, extra = SearchPlayer, {"search_ms": args.search_ms, "memory": args.memory}
        if args.replays:
            extra["search_log"] = str(Path(args.replays) / "search_log.jsonl")
    if args.public:
        account = AccountConfiguration(os.environ["SHOWDOWN_USERNAME"], os.environ["SHOWDOWN_PASSWORD"])
        # The timer keeps an abandoned battle from hanging for either side.
        extra["start_timer_on_battle_start"] = True
    else:
        # Random suffixes: concurrent benchmarks on one server must not share logins.
        account = AccountConfiguration.generate("Policy", rand=True)
    player = player_class(
        account_configuration=account,
        **extra,
        policy=MaskablePPO.load(args.model_path).policy,
        deterministic=not args.stochastic,
        damage_check=args.damage_check,
        turn_order=args.turn_order,
        save_replays=args.replays or False,
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=ShowdownServerConfiguration if args.public else server,
        max_concurrent_battles=args.concurrency,
    )

    if args.vs or args.vs_model:
        common = dict(account_configuration=AccountConfiguration.generate("Opponent", rand=True),
                      battle_format=BATTLE_FORMAT, team=build_team(args.opponent_team, seed=args.seed),
                      server_configuration=server, max_concurrent_battles=args.concurrency)
        if args.vs_model:
            opponent = PolicyPlayer(policy=MaskablePPO.load(args.vs_model, device="cpu").policy,
                                    deterministic=not args.opponent_stochastic, **common)
        else:
            opponent = OPPONENTS[args.vs](**common)
        await asyncio.wait_for(player.battle_against(opponent, n_battles=args.battles),
            timeout=args.timeout or max(120, args.battles * 30))
    elif args.ladder:
        await player.ladder(args.battles)
    else:
        print(f"Challenge {player.username} to {BATTLE_FORMAT} on port {args.server_port}.", flush=True)
        await player.accept_challenges(None, args.battles)

    finished = player.n_finished_battles
    won = player.n_won_battles
    win_rate = won / max(finished, 1)
    lo, hi = wilson_interval(won, finished)
    print(
        f"Won {won} / {finished} battles ({win_rate:.1%}, "
        f"95% CI {lo:.1%}-{hi:.1%})."
    )
    if args.damage_check or args.turn_order:
        from showdown_vgc_agent.damage_check import counts
        print(f"Check changed {counts['changed']} of {counts['move_turns']} move turns.")
    if args.search:
        print(f"Search chose {player.search_counts['searched']} move turns, "
              f"fell back to the network on {player.search_counts['fallback']}.")
        player.close()
    if args.replays:
        print(f"Replays are in {Path(args.replays).resolve()}")
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**vars(args), "format": BATTLE_FORMAT,
            "wins": won, "finished": finished, "win_rate": win_rate,
            "wilson_95": [lo, hi]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
