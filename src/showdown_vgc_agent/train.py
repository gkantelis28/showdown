"""Train a VGC doubles agent via self-play against a scripted opponent.

Requires a local Pokemon Showdown server running (see README.md) unless
you point --server at a remote one.
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import sys
import uuid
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


def close_training_env(env, failed=False):
    # SubprocVecEnv.close waits for pending replies. After one worker dies,
    # another can be stuck in a battle, so graceful close can block forever.
    if failed and isinstance(env, SubprocVecEnv):
        for process in env.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        for remote in env.remotes:
            remote.close()
        env.closed = True
        return
    env.close()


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
    round-robin after an immutable initial anchor, keeping at most
    `pool_size` snapshots. A new snapshot is added about every 25k steps.
    """

    def __init__(
        self, snapshot_dir: Path, pool_size: int = 10, fixed: list[str] | None = None, verbose: int = 0
    ) -> None:
        super().__init__(verbose)
        # Saved champions that stay in the pool alongside the rolling
        # snapshots (a hall of fame), so later policies keep facing them.
        self._fixed = [str(Path(p).resolve()) for p in fixed or []]
        missing = [p for p in self._fixed if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"League opponents not found: {missing}")
        if pool_size < 2:
            raise ValueError("Self-play pool must retain an anchor and at least one recent snapshot")
        self._dir = snapshot_dir
        self._pool_size = pool_size
        self._snapshots: list[str] = []
        self._counter = 0
        self._last_snapshot_step = 0

    def _snapshot(self) -> None:
        slot = 0 if self._counter == 0 else 1 + (self._counter - 1) % (self._pool_size - 1)
        path = str(self._dir / f"snapshot_{slot}.zip")
        self.model.save(path)
        self._counter += 1
        if path not in self._snapshots:
            self._snapshots.append(path)
        (self._dir / "league.json").write_text(json.dumps({
            "counter": self._counter, "snapshots": self._snapshots,
            "observation_size": list(self.model.observation_space.shape),
            "actions": int(self.model.action_space.n),
        }), encoding="utf-8")

    def _rearm(self) -> None:
        for i in range(self.training_env.num_envs):
            self.training_env.env_method(
                "load_opponent_policy", random.choice(self._snapshots + self._fixed), indices=[i]
            )

    def _on_training_start(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        manifest = self._dir / "league.json"
        if manifest.exists():
            state = json.loads(manifest.read_text(encoding="utf-8"))
            if state["observation_size"] != list(self.model.observation_space.shape) or state["actions"] != self.model.action_space.n:
                raise ValueError("League policy schema differs; use a new league directory")
            self._counter = state["counter"]
            self._snapshots = state["snapshots"]
            if not all(Path(p).exists() for p in self._snapshots):
                raise FileNotFoundError("League snapshot missing; restore it or use a new league directory")
        else:
            self._snapshot()
        self._last_snapshot_step = self.model.num_timesteps
        self._rearm()

    def _on_rollout_end(self) -> None:
        if self.model.num_timesteps - self._last_snapshot_step >= 25_000:
            self._snapshot()
            self._last_snapshot_step = self.model.num_timesteps
        self._rearm()

    def _on_step(self) -> bool:
        return True


class WinRateCallback(BaseCallback):
    """Log rolling win rate to the SB3 logger (stdout + TensorBoard).

    Counts actual terminal battle outcomes from info, independently of
    reward shaping. poke-env's player counters reset every episode.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._battles = 0
        self._wins = 0
        self._rollout_battles = 0
        self._rollout_wins = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and info.get("battle_finished"):
                self._rollout_battles += 1
                self._rollout_wins += int(info.get("battle_won") is True)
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
    seed: int = 0,
    obs_version: int = 5,
    league_anchor: str = "heuristic",
    anchor_share: float = 0.2,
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
            seed=seed + i * 2,
            obs_version=obs_version,
            league_anchor=league_anchor,
            anchor_share=anchor_share,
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
        default="pool:train",
        help='Team file name under teams/, or "pool" to draw a fresh '
        "validated training team every battle; pool:eval selects held-out teams.",
    )
    parser.add_argument(
        "--opponent",
        choices=[*sorted(OPPONENTS), "self"],
        default="heuristic",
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--league-dir", type=Path, help="Persistent snapshot pool to reuse across training phases")
    parser.add_argument("--league-anchor", choices=sorted(OPPONENTS), default="heuristic",
                        help="Scripted player mixed into self-play (default heuristic)")
    parser.add_argument("--anchor-share", type=float, default=0.2,
                        help="Share of self-play battles against the scripted anchor (default 0.2)")
    parser.add_argument("--league-fixed", default="",
                        help="Comma-separated saved models that always stay in the self-play pool")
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
        default=3e-4,
        help="PPO learning rate (default 3e-4); target-kl bounds updates.",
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
    parser.add_argument(
        "--obs-version",
        type=int,
        choices=[5, 6, 7],
        default=None,
        help="Observation version (default: the loaded model's, else 5). "
        "Upgrade a v5 model with `python -m showdown_vgc_agent.target_policy --observation 6`.",
    )
    args = parser.parse_args()

    if args.load:
        from showdown_vgc_agent.envs import observation_version

        saved = observation_version(MaskablePPO.load(args.load, device="cpu").observation_space.shape[0])
        if args.obs_version not in (None, saved):
            parser.error(f"--load model uses observation v{saved}, not v{args.obs_version}")
        args.obs_version = saved
    args.obs_version = args.obs_version or 5

    if args.n_envs < 1 or args.timesteps < 1 or (args.n_steps is not None and args.n_steps < 2):
        parser.error("n-envs/timesteps must be positive and n-steps must be >= 2")
    if args.checkpoint_freq < 0:
        parser.error("checkpoint-freq must be nonnegative")

    n_steps = args.n_steps or max(DEFAULT_ROLLOUT_STEPS // args.n_envs, 1)
    server_ports = [int(p) for p in args.server_ports.split(",")]
    for port in server_ports:
        try:
            with socket.create_connection(("localhost", port), timeout=3):
                pass
        except OSError as error:
            raise RuntimeError(f"Showdown is not listening on port {port}; start the M-C server first.") from error
    env = build_vec_env(
        args.team, args.opponent, args.opponent_team, args.n_envs, server_ports, args.seed,
        obs_version=args.obs_version, league_anchor=args.league_anchor, anchor_share=args.anchor_share,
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
            args.load, env=env, tensorboard_log="runs", n_steps=n_steps,
            learning_rate=args.learning_rate, n_epochs=args.n_epochs,
            target_kl=args.target_kl,
            seed=args.seed,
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
            seed=args.seed,
            policy_kwargs={
                "features_extractor_class": VGCFeaturesExtractor,
                "net_arch": net_arch,
            },
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    from showdown_vgc_agent.config import BATTLE_FORMAT
    metadata = {**vars(args), "format": BATTLE_FORMAT, "action_schema": "joint47-v1",
                "observation_schema": f"mc-preview-v{args.obs_version}",
                "policy_class": type(model.policy).__name__}
    save_path.with_suffix(".run.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    win_cb = WinRateCallback()
    callbacks: list[BaseCallback] = [win_cb]
    if args.opponent == "self":
        callbacks.append(SelfPlayCallback(args.league_dir or save_path.parent / ".selfplay" / uuid.uuid4().hex,
                                          fixed=[p for p in args.league_fixed.split(",") if p]))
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
        failed = sys.exc_info()[0] is not None
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(save_path))
        finally:
            close_training_env(env, failed=failed)

    wins, battles = win_cb.totals
    print(
        f"Saved model to {save_path}.zip "
        f"({wins}/{battles} battles won, {wins / max(battles, 1):.1%})"
    )


if __name__ == "__main__":
    main()
