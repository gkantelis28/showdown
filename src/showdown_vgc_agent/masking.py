from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class FlattenActionMaskWrapper(gym.Wrapper):
    """Splits poke-env's Dict(observation, action_mask) observation into a
    plain Box observation plus an `action_masks()` hook, so the env can be
    used with sb3-contrib's MaskablePPO/ActionMasker.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = env.observation_space["observation"]
        self._action_mask: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._action_mask = obs["action_mask"]
        return obs["observation"], info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._action_mask = obs["action_mask"]
        return obs["observation"], reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        assert self._action_mask is not None, "call reset() before action_masks()"
        return self._action_mask


def mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()
