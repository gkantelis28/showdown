"""Custom SB3 feature extractor with item/ability embedding tables.

The observation Box ends with 24 integer vocab indices (12 item, 12
ability - see envs.py). This extractor slices those off, maps them
through learned embedding tables, and concatenates the result with the
continuous head. Index 0 ("unknown / none") is a normal, trainable
embedding row, so the network learns a representation for "not yet
revealed" rather than being fed a magic number.
"""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from showdown_vgc_agent.envs import ABILITY_OFFSET, ITEM_OFFSET, N_CONTINUOUS, TEAM_SIZE
from showdown_vgc_agent.vocab import N_ABILITIES, N_ITEMS

N_MON_SLOTS = 2 * TEAM_SIZE  # 12 item indices, 12 ability indices


class VGCFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: spaces.Box,
        item_embed_dim: int = 8,
        ability_embed_dim: int = 8,
    ) -> None:
        features_dim = (
            N_CONTINUOUS
            + N_MON_SLOTS * item_embed_dim
            + N_MON_SLOTS * ability_embed_dim
        )
        super().__init__(observation_space, features_dim=features_dim)
        self.item_embedding = torch.nn.Embedding(N_ITEMS, item_embed_dim)
        self.ability_embedding = torch.nn.Embedding(N_ABILITIES, ability_embed_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        continuous = observations[:, :N_CONTINUOUS]
        # Stored as float32 in the Box; indices are exact integers.
        item_idx = observations[:, ITEM_OFFSET:ABILITY_OFFSET].long()
        ability_idx = observations[:, ABILITY_OFFSET:].long()
        # Clamp defensively so an out-of-range index can never index-error
        # a live training run (should never trigger given the vocab check).
        item_idx = item_idx.clamp_(0, N_ITEMS - 1)
        ability_idx = ability_idx.clamp_(0, N_ABILITIES - 1)

        batch = observations.shape[0]
        item_emb = self.item_embedding(item_idx).reshape(batch, -1)
        ability_emb = self.ability_embedding(ability_idx).reshape(batch, -1)
        return torch.cat([continuous, item_emb, ability_emb], dim=1)
