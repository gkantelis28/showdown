"""Train a VGC doubles agent against scripted opponents or a frozen
snapshot of itself (self-play).

Requires a local Pokemon Showdown server running (see README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from poke_env import LocalhostServerConfiguration
from poke_env.environment.single_agent_wrapper import SingleAgentWrapper
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import CheckpointCallback

from showdown_vgc_agent.agent import TrainedAgentPlayer
from showdown_vgc_agent.config import BATTLE_FORMAT, DEFAULT_TEAM, load_team
from showdown_vgc_agent.envs import VGCDoublesEnv
from showdown_vgc_agent.masking import FlattenActionMaskWrapper, mask_fn

SCRIPTED_OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer,
}


def build_opponent(name: str, snapshot: str | None, team: str) -> Player:
    kwargs = dict(
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
        accept_open_team_sheet=True,
    )
    if name == "snapshot":
        if not snapshot:
            raise SystemExit("--opponent snapshot requires --snapshot-path")
        return TrainedAgentPlayer(model_path=snapshot, **kwargs)
    return SCRIPTED_OPPONENTS[name](**kwargs)


def build_env(team: str, opponent: Player) -> ActionMasker:
    battle_env = VGCDoublesEnv(
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
        # Reg M-B uses Open Team Sheets; accepting reveals the opponent's
        # full team to the observation from turn 1.
        accept_open_team_sheet=True,
        # Fall back to a random legal move on an illegal action instead of
        # raising: the per-slot action masks cannot express joint
        # constraints (both slots Terastallizing, or switching into the
        # same mon), so occasional incompatible pairs are expected.
        strict=False,
    )
    single_agent_env = SingleAgentWrapper(battle_env, opponent)
    flattened_env = FlattenActionMaskWrapper(single_agent_env)
    return ActionMasker(flattened_env, mask_fn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--team",
        default=DEFAULT_TEAM,
        help="Team file name under teams/ (Showdown export format).",
    )
    parser.add_argument(
        "--opponent",
        choices=sorted(SCRIPTED_OPPONENTS) + ["snapshot"],
        default="max_damage",
        help="Scripted opponent, or 'snapshot' for self-play against a "
        "frozen copy of a previously trained model.",
    )
    parser.add_argument(
        "--snapshot-path",
        default=None,
        help="Model .zip to use as the frozen self-play opponent.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Continue training from this saved model instead of starting fresh.",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--save-path", default="models/ppo_vgc")
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=20_000,
        help="Save a checkpoint every N timesteps (0 disables).",
    )
    parser.add_argument(
        "--tensorboard-log",
        default=None,
        help="Directory for TensorBoard logs (requires tensorboard installed).",
    )
    args = parser.parse_args()

    team = load_team(args.team)
    opponent = build_opponent(args.opponent, args.snapshot_path, team)
    env = build_env(team, opponent)

    if args.resume_from:
        model = MaskablePPO.load(args.resume_from, env=env)
    else:
        model = MaskablePPO(
            "MlpPolicy", env, verbose=1, tensorboard_log=args.tensorboard_log
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = []
    if args.checkpoint_freq:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.checkpoint_freq,
                save_path=str(save_path.parent / "checkpoints"),
                name_prefix=save_path.name,
            )
        )

    model.learn(total_timesteps=args.timesteps, callback=callbacks or None)

    model.save(str(save_path))
    print(f"Saved model to {save_path}.zip")


if __name__ == "__main__":
    main()
