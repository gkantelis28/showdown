"""Train a VGC doubles agent via self-play against a scripted opponent.

Requires a local Pokemon Showdown server running (see README.md) unless
you point --server at a remote one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from poke_env import LocalhostServerConfiguration
from poke_env.environment.single_agent_wrapper import SingleAgentWrapper
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from showdown_vgc_agent.config import BATTLE_FORMAT, load_team
from showdown_vgc_agent.envs import VGCDoublesEnv
from showdown_vgc_agent.masking import FlattenActionMaskWrapper, mask_fn

OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer,
}


def build_env(team: str, opponent_name: str) -> ActionMasker:
    battle_env = VGCDoublesEnv(
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
    )
    opponent = OPPONENTS[opponent_name](
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
    )
    single_agent_env = SingleAgentWrapper(battle_env, opponent)
    flattened_env = FlattenActionMaskWrapper(single_agent_env)
    return ActionMasker(flattened_env, mask_fn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--team",
        default="sample_team.txt",
        help="Team file name under teams/ (Showdown export format).",
    )
    parser.add_argument(
        "--opponent",
        choices=sorted(OPPONENTS),
        default="max_damage",
        help="Scripted opponent to train against.",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--save-path", default="models/ppo_vgc")
    args = parser.parse_args()

    team = load_team(args.team)
    env = build_env(team, args.opponent)

    model = MaskablePPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=args.timesteps)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"Saved model to {save_path}.zip")


if __name__ == "__main__":
    main()
