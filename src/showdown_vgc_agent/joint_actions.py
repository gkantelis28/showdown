"""Champions action pairs: switches, moves and Mega Evolution only.

A single categorical distribution makes cross-slot constraints part of
PPO's likelihood, rather than repairing sampled actions behind its back.
"""
import gymnasium as gym
import numpy as np

SLOT_ACTIONS = 47
N_ACTIONS = SLOT_ACTIONS ** 2


def decode_action(action):
    return np.array(divmod(int(action), SLOT_ACTIONS), dtype=np.int64)


def joint_mask(slot_mask):
    slots = np.asarray(slot_mask, dtype=bool).reshape(2, -1)[:, :SLOT_ACTIONS]
    mask = np.logical_and.outer(slots[0], slots[1])
    # A switch destination and the once-per-battle Mega cannot be shared.
    for i in range(1, 7):
        mask[i, i] = False
    mask[27:47, 27:47] = False
    mask[0, 0] = False
    # A waiting/finished player has no decision. Its action is ignored by
    # poke-env; keep the distribution nonempty for vectorized prediction.
    if not mask.any() and slots[0, 0] and slots[1, 0]:
        mask[0, 0] = True
    if not mask.any():
        raise ValueError("No legal Champions action pair; inspect request/masks.")
    return mask.ravel()


class JointActionWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

    def action_masks(self):
        return joint_mask(self.env.action_masks())

    def step(self, action):
        if not self.action_masks()[int(action)]:
            raise ValueError(f"Illegal joint action: {action}")
        return self.env.step(decode_action(action))
