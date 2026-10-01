"""Custom SB3 feature extractor with item / ability / move embeddings.

The observation Box ends with 88 integer vocab indices (12 item, 12
ability, 64 move - see envs.py). This extractor slices those off, maps
them through learned embedding tables, and concatenates the result with
the continuous head. Index 0 ("unknown / none") is a normal, trainable
embedding row, so the network learns a representation for "not yet
revealed" rather than being fed a magic number.

Two deliberate choices come out of the v3 post-mortem:

- The continuous head is LayerNorm'd. Its features are individually
  bounded to [0, 1] but wildly different in scale and sparsity (one-hot
  flags next to normalized stats), and they were previously fed raw
  alongside unnormalized embedding output. There is no VecNormalize in
  the training stack because it would also "normalize" the categorical
  indices, corrupting them before they were ever looked up.
- Embedding tables are initialized small (std 0.1 rather than torch's
  default unit normal). At v3's widths that default injected a few
  hundred dimensions of loud random noise into every observation, which
  the policy had to learn to ignore before it could learn anything else.
"""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from showdown_vgc_agent.envs import (
    ABILITY_OFFSET,
    ITEM_OFFSET,
    MOVE_OFFSET,
    N_CONTINUOUS,
    N_MOVE_SLOTS,
    OBSERVATION_SIZE,
    TEAM_SIZE,
)
from showdown_vgc_agent.vocab import N_ABILITIES, N_ITEMS, N_MOVES

N_MON_SLOTS = 2 * TEAM_SIZE  # 12 item indices, 12 ability indices
_EMBEDDING_INIT_STD = 0.1


class VGCFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: spaces.Box,
        item_embed_dim: int = 8,
        ability_embed_dim: int = 8,
        move_embed_dim: int = 12,
    ) -> None:
        # Observation v6's position block follows the categorical indices;
        # it is already in [0, 1] and is passed through last, so a v5
        # network's feature positions are unchanged (see target_policy).
        n_extra = observation_space.shape[0] - OBSERVATION_SIZE
        features_dim = (
            N_CONTINUOUS
            + N_MON_SLOTS * item_embed_dim
            + N_MON_SLOTS * ability_embed_dim
            + N_MOVE_SLOTS * move_embed_dim
            + n_extra
        )
        super().__init__(observation_space, features_dim=features_dim)
        self.item_embedding = torch.nn.Embedding(N_ITEMS, item_embed_dim)
        self.ability_embedding = torch.nn.Embedding(N_ABILITIES, ability_embed_dim)
        self.move_embedding = torch.nn.Embedding(N_MOVES, move_embed_dim)
        for table in (self.item_embedding, self.ability_embedding, self.move_embedding):
            torch.nn.init.normal_(table.weight, mean=0.0, std=_EMBEDDING_INIT_STD)
        self.continuous_norm = torch.nn.LayerNorm(N_CONTINUOUS)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        continuous = self.continuous_norm(observations[:, :N_CONTINUOUS])
        # Stored as float32 in the Box; indices are exact integers.
        item_idx = observations[:, ITEM_OFFSET:ABILITY_OFFSET].long()
        ability_idx = observations[:, ABILITY_OFFSET:MOVE_OFFSET].long()
        move_idx = observations[:, MOVE_OFFSET:OBSERVATION_SIZE].long()
        # Clamp defensively so an out-of-range index can never index-error
        # a live training run (should never trigger given the vocab check).
        item_idx = item_idx.clamp_(0, N_ITEMS - 1)
        ability_idx = ability_idx.clamp_(0, N_ABILITIES - 1)
        move_idx = move_idx.clamp_(0, N_MOVES - 1)

        batch = observations.shape[0]
        return torch.cat(
            [
                continuous,
                self.item_embedding(item_idx).reshape(batch, -1),
                self.ability_embedding(ability_idx).reshape(batch, -1),
                self.move_embedding(move_idx).reshape(batch, -1),
                observations[:, OBSERVATION_SIZE:],
            ],
            dim=1,
        )
