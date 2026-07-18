"""Run a trained model as a Player, either against the local ladder or a
single scripted opponent, for evaluation.
"""

from __future__ import annotations

import argparse
import asyncio

import numpy as np
from poke_env import LocalhostServerConfiguration
from poke_env.battle import DoubleBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder
from sb3_contrib import MaskablePPO

from showdown_vgc_agent.config import BATTLE_FORMAT, load_team
from showdown_vgc_agent.envs import VGCDoublesEnv, embed_double_battle


class TrainedAgentPlayer(Player):
    def __init__(self, model_path: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model = MaskablePPO.load(model_path)

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        observation = embed_double_battle(battle)
        action_mask = np.array(VGCDoublesEnv.get_action_mask(battle))
        action, _ = self.model.predict(
            observation, action_masks=action_mask, deterministic=True
        )
        return VGCDoublesEnv.action_to_order(action, battle, strict=False)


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
    args = parser.parse_args()

    team = load_team(args.team)
    player = TrainedAgentPlayer(
        model_path=args.model_path,
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
    )

    if args.ladder:
        await player.ladder(args.battles)
    else:
        await player.accept_challenges(None, args.battles)

    print(f"Won {player.n_won_battles} / {player.n_finished_battles} battles.")


if __name__ == "__main__":
    asyncio.run(main())
