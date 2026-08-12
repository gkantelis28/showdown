"""Train a VGC doubles agent via self-play against a scripted opponent.

Requires a local Pokemon Showdown server running (see README.md) unless
you point --server at a remote one.
"""

from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from showdown_vgc_agent.features import VGCFeaturesExtractor
from showdown_vgc_agent.players import OPPONENTS
from showdown_vgc_agent.vec_env import make_env

# Rollout size (n_steps * n_envs) held fixed as --n-envs changes, so that
# adding workers buys wall-clock time without also silently changing PPO's
# update cadence - otherwise 8 envs at the SB3 default n_steps=2048 would
# mean 8x fewer gradient updates for the same budget, and no run would be
# comparable to the three that came before it.
DEFAULT_ROLLOUT_STEPS = 2048


class SelfPlayCallback(BaseCallback):
    """Drive the snapshot opponent for self-play training.

    Keeps a rolling pool of recent policy snapshots; after every rollout
    each env is re-armed with an independently drawn one. Playing against
    a pool (rather than only the latest self) damps the rock-paper-
    scissors cycling that pure latest-self-play is prone to; drawing
    per-env rather than per-rollout means the learner faces several
    different opponents at once.

    Snapshots go to disk rather than into memory: the envs live in other
    processes, so the opponent can only be reached through
    `env_method("load_opponent_policy", path)`. Slots are written
    round-robin, so the pool holds the last `pool_size` snapshots and the
    directory stays capped at pool_size * ~16 MB.
    """

    def __init__(
        self, snapshot_dir: Path, pool_size: int = 10, verbose: int = 0
    ) -> None:
        super().__init__(verbose)
        self._dir = snapshot_dir
        self._pool_size = pool_size
        self._snapshots: list[str] = []
        self._counter = 0

    def _snapshot(self) -> None:
        path = str(self._dir / f"snapshot_{self._counter % self._pool_size}.zip")
        self.model.save(path)
        self._counter += 1
        if path not in self._snapshots:
            self._snapshots.append(path)

    def _rearm(self) -> None:
        for i in range(self.training_env.num_envs):
            self.training_env.env_method(
                "load_opponent_policy", random.choice(self._snapshots), indices=[i]
            )

    def _on_training_start(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._snapshot()
        self._rearm()

    def _on_rollout_end(self) -> None:
        self._snapshot()
        self._rearm()

    def _on_step(self) -> bool:
        return True


class WinRateCallback(BaseCallback):
    """Log rolling win rate to the SB3 logger (stdout + TensorBoard).

    Counts battle outcomes from episode-terminal rewards: with
    victory_value=30 in calc_reward, the terminal reward's sign is
    decided by the battle result. (The poke-env players' own win
    counters are useless here - env.reset() wipes them every episode.)
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._battles = 0
        self._wins = 0
        self._rollout_battles = 0
        self._rollout_wins = 0

    def _on_step(self) -> bool:
        for done, reward in zip(self.locals["dones"], self.locals["rewards"]):
            if done:
                self._rollout_battles += 1
                self._rollout_wins += int(reward > 0)
        return True

    def _on_rollout_end(self) -> None:
        if self._rollout_battles:
            self.logger.record(
                "battle/win_rate", self._rollout_wins / self._rollout_battles
            )
        self._battles += self._rollout_battles
        self._wins += self._rollout_wins
        self.logger.record("battle/total_battles", self._battles)
        self._rollout_battles = self._rollout_wins = 0

    @property
    def totals(self) -> tuple[int, int]:
        return self._wins + self._rollout_wins, self._battles + self._rollout_battles


def build_vec_env(
    team_name: str,
    opponent_name: str,
    opponent_team: str,
    n_envs: int,
    server_ports: list[int],
) -> VecEnv:
    """Build `n_envs` training envs, in worker processes when n_envs > 1.

    Envs are dealt round-robin across `server_ports`. One Showdown server
    is single-threaded and tops out near 147 steps/s, so past ~8 envs the
    only thing that buys more throughput is another server process, not
    another worker. n_envs == 1 stays in-process (DummyVecEnv) so
    tracebacks and pdb still work.
    """
    env_fns = [
        partial(
            make_env,
            team_name=team_name,
            opponent_name=opponent_name,
            opponent_team=opponent_team,
            server_port=server_ports[i % len(server_ports)],
        )
        for i in range(n_envs)
    ]
    if n_envs == 1:
        return DummyVecEnv(env_fns)
    # spawn is the only start method on Windows, and it is what makes the
    # module-level factory in vec_env.py a requirement rather than a style
    # choice: the children re-import instead of forking our memory.
    return SubprocVecEnv(env_fns, start_method="spawn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--team",
        default="sample_team.txt",
        help='Team file name under teams/, or "pool" to draw a fresh '
        "validated team every battle. A single fixed team caps what team "
        "preview can learn: with our six constant, one best-four is "
        "optimal against everything - which is exactly what the first "
        "team-preview run produced (the same four in 200 of 200 battles).",
    )
    parser.add_argument(
        "--opponent",
        choices=[*sorted(OPPONENTS), "self"],
        default="max_damage",
        help='Scripted opponent to train against, or "self" for self-play '
        "against snapshots of the agent's own policy.",
    )
    parser.add_argument(
        "--opponent-team",
        default="pool",
        help='"pool" (default) samples a random validated team from teams/pool/ '
        "each battle; otherwise a team file name under teams/.",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Battles to run in parallel, each in its own process (default "
        "8: 63 -> 136 steps/s, since a single env spends nearly all its time "
        "blocked on websocket round trips). Returns flatten past ~8 against "
        "one server - add servers via --server-ports to go further. 1 keeps "
        "everything in-process for debugging.",
    )
    parser.add_argument(
        "--server-ports",
        default="8000",
        help="Comma-separated ports of the Showdown servers to spread envs "
        "across (default 8000). One server is a single-threaded Node process "
        "that saturates a core at ~147 steps/s, so beyond ~8 envs throughput "
        "only improves by adding servers: `node pokemon-showdown start "
        "--no-security 8001` for each extra port.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help=f"PPO rollout length PER ENV. Defaults to "
        f"{DEFAULT_ROLLOUT_STEPS}//n_envs, holding the total rollout at "
        f"{DEFAULT_ROLLOUT_STEPS} steps so that changing --n-envs does not "
        "also change the number of gradient updates per timestep.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="PPO learning rate (default 1e-4). SB3's 3e-4 default was too "
        "hot for the wider obs-v4 network - approx_kl climbed to 0.26.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=4,
        help="PPO epochs per rollout (default 4; SB3's default of 10 "
        "re-fits the same batch until the policy drifts far off-trust-region).",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.03,
        help="Stop a rollout's epochs early once approx_kl exceeds this "
        "(default 0.03). SB3 defaults to None, i.e. no limit at all.",
    )
    parser.add_argument(
        "--net-arch",
        default="512,256",
        help="Comma-separated hidden layer sizes for the policy/value MLP "
        "(default 512,256 for the ~1000-dim obs-v4 feature space; SB3's "
        "default 64,64 bottlenecks it badly). Ignored when --load is given.",
    )
    parser.add_argument("--save-path", default="models/ppo_vgc")
    parser.add_argument(
        "--load",
        default=None,
        help="Path to a saved model (.zip) to continue training from.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=20_000,
        help="Save a checkpoint every N steps (0 disables).",
    )
    args = parser.parse_args()

    n_steps = args.n_steps or max(DEFAULT_ROLLOUT_STEPS // args.n_envs, 1)
    server_ports = [int(p) for p in args.server_ports.split(",")]
    env = build_vec_env(
        args.team, args.opponent, args.opponent_team, args.n_envs, server_ports
    )
    print(
        f"{args.n_envs} parallel env(s) over {len(server_ports)} server(s) "
        f"{server_ports}, n_steps={n_steps} "
        f"(rollout = {n_steps * args.n_envs} steps)."
    )

    if args.load:
        # n_steps has to be passed through: SB3 restores the saved value
        # over the constructor's, and the rollout buffer is sized from it
        # in _setup_model(), so resuming at a different --n-envs would
        # otherwise build a buffer for the old topology.
        model = MaskablePPO.load(
            args.load, env=env, tensorboard_log="runs", n_steps=n_steps
        )
        print(f"Resumed from {args.load} at {model.num_timesteps} steps.")
    else:
        # Custom extractor turns the observation's trailing item/ability/
        # move vocab indices into learned embeddings and normalizes the
        # continuous head (see features.py). The net must be wide enough to
        # actually use the ~1000-dim feature space - SB3's default [64, 64]
        # bottlenecks it (obs-v3 plateaued low with the default).
        net_arch = [int(w) for w in args.net_arch.split(",")]
        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log="runs",
            learning_rate=args.learning_rate,
            n_steps=n_steps,
            n_epochs=args.n_epochs,
            target_kl=args.target_kl,
            policy_kwargs={
                "features_extractor_class": VGCFeaturesExtractor,
                "net_arch": net_arch,
            },
        )

    save_path = Path(args.save_path)
    win_cb = WinRateCallback()
    callbacks: list[BaseCallback] = [win_cb]
    if args.opponent == "self":
        callbacks.append(SelfPlayCallback(save_path.parent / ".selfplay"))
    if args.checkpoint_freq:
        callbacks.append(
            CheckpointCallback(
                # CheckpointCallback counts *vector* steps, so the raw
                # value would stretch to checkpoint_freq * n_envs real
                # timesteps between saves.
                save_freq=max(args.checkpoint_freq // args.n_envs, 1),
                save_path=str(save_path.parent / "checkpoints"),
                name_prefix=save_path.name,
            )
        )
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            reset_num_timesteps=not args.load,
        )
    finally:
        # Always save: a 6-hour run that dies on a websocket hiccup at 90%
        # should still leave a usable model behind.
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        env.close()

    wins, battles = win_cb.totals
    print(
        f"Saved model to {save_path}.zip "
        f"({wins}/{battles} battles won, {wins / max(battles, 1):.1%})"
    )


if __name__ == "__main__":
    main()
