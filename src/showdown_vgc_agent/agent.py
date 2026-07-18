from __future__ import annotations

import numpy as np
from poke_env.battle import DoubleBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder
from sb3_contrib import MaskablePPO

from showdown_vgc_agent.envs import VGCDoublesEnv, embed_double_battle


class TrainedAgentPlayer(Player):
    """A Player driven by a saved MaskablePPO policy.

    Used both for real play (ladder/challenges via play.py) and as a frozen
    snapshot opponent during self-play training.
    """

    def __init__(self, model_path: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model = MaskablePPO.load(model_path)

    def _predict(self, battle: DoubleBattle) -> np.ndarray:
        observation = embed_double_battle(battle)
        action_mask = np.array(VGCDoublesEnv.get_action_mask(battle))
        action, _ = self.model.predict(
            observation, action_masks=action_mask, deterministic=True
        )
        return action

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        return VGCDoublesEnv.action_to_order(
            self._predict(battle), battle, strict=False
        )

    def teampreview(self, battle: DoubleBattle) -> str:
        """Pick the bring-4 with the policy, mirroring how the training env
        surfaces teampreview as two pairs of selections.
        """
        picks: list[int] = []
        for _ in range(2):
            action = self._predict(battle)
            for value in action:
                pick = int(value)
                if pick < 1 or pick > len(battle.team) or pick in picks:
                    pick = next(
                        i
                        for i in range(1, len(battle.team) + 1)
                        if i not in picks
                    )
                picks.append(pick)
            for i, mon in enumerate(battle.team.values(), start=1):
                mon._selected_in_teampreview = i in picks
        return "/team " + "".join(str(p) for p in picks)
