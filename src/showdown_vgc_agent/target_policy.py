"""Target-aware joint action head.

The round-8 audit (docs/AUDIT_ROUND8.md) found every checkpoint from the
2M-step warmup onward choosing between the two foes at chance: it picked
the more type-effective foe 51-54% of the time (the scripted heuristic:
99%), sent 4.4% of single-target attacks into immunities, and ignored
the per-move effectiveness features that the observation already holds
(swapping them left the action unchanged 90-94% of the time).

The information is present; the action head gives it no path. Each of
the 47x47 joint actions has its own independent logit, so "Close Combat
at foe 2 is bad because foe 2 is a Ghost" has to be learned separately
for every partner action, and for every move slot and target.

This head keeps the joint logits and adds, per slot, a bonus computed
from features of each (move, target) option - expected damage, relative
effectiveness, immunity, ally hit, spread damage - taken from the
observation, weighted by a gate on the policy latent:

    logit(x, y) = joint(x, y) + gate(h) . phi_a(x) + gate(h) . phi_b(y)

The gate is zero-initialised, so a policy upgraded from an existing
checkpoint is initially identical to it; see `upgrade`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from showdown_vgc_agent import envs as E
from showdown_vgc_agent.joint_actions import SLOT_ACTIONS

N_TARGET_FEATURES = 5
# Observation v6 adds the target foe's hp, bound to its slot; v7 adds
# expected damage relative to the target's remaining hp and a KO score.
N_TARGET_FEATURES_V6 = 6
N_TARGET_FEATURES_V7 = 7
_OWN_ACTIVE = [E._GLOBAL + i * E._OWN_ACTIVE for i in range(E.ACTIVE_SLOTS)]
# move_properties layout (vocab.py): base power, accuracy, ..., spread at 6.
_BP, _ACC, _SPREAD = 0, 1, 6
_SPREAD_MODIFIER = 0.75


def n_target_features(observation_size: int) -> int:
    return {5: N_TARGET_FEATURES, 6: N_TARGET_FEATURES_V6, 7: N_TARGET_FEATURES_V7}[
        E.observation_version(observation_size)]


def slot_option_features(obs: torch.Tensor, slot: int) -> torch.Tensor:
    """(batch, 47, F) features of each of a slot's actions; F is 5, 6 with
    observation v6, or 7 with v7.

    Pass and switches get zeros. Move actions 7-26 and their Mega twins
    27-46 share features: move k = (a - 7) % 20 // 5, target (a - 7) % 5 - 2.
    """
    batch = obs.shape[0]
    n = n_target_features(obs.shape[1])
    version = E.observation_version(obs.shape[1])
    features = obs.new_zeros(batch, 4, 5, n)
    for k in range(E.MAX_MOVES_PER_POKEMON):
        base = _OWN_ACTIVE[slot] + k * E._MOVE_SLOT
        power = obs[:, base + _BP] * obs[:, base + _ACC]
        damaging = (obs[:, base + _BP] > 0).float()
        spread = obs[:, base + _SPREAD]
        eff = obs[:, base + E.N_MOVE_PROPS: base + E.N_MOVE_PROPS + 2] * 4.0  # vs foe a, b
        for foe in range(2):
            j = 3 + foe  # target code 1 or 2
            mine, other = eff[:, foe], eff[:, 1 - foe]
            features[:, k, j, 0] = power * mine / 2.0
            features[:, k, j, 1] = (mine - other) / 4.0
            features[:, k, j, 2] = damaging * (mine == 0).float() * (other > 0).float()
            if version == 6:
                hp = obs[:, E.POSITION_OFFSET + (2 + foe) * E._POSITION_MON + 1]
                features[:, k, j, 5] = damaging * hp
            elif version == 7:
                i = E.DAMAGE_OFFSET + slot * 8 + k * 2 + foe
                features[:, k, j, 5] = obs[:, i]
                features[:, k, j, 6] = obs[:, i + E._DAMAGE_PAIRS]
        features[:, k, 2, 4] = spread * power * _SPREAD_MODIFIER * eff.sum(dim=1) / 2.0
        if version == 7:
            # Spread moves (target code 0): the damage block already applies
            # the spread modifier per foe; credit both foes.
            i = E.DAMAGE_OFFSET + slot * 8 + k * 2
            features[:, k, 2, 5] = spread * (obs[:, i] + obs[:, i + 1])
            features[:, k, 2, 6] = spread * (obs[:, i + E._DAMAGE_PAIRS] + obs[:, i + 1 + E._DAMAGE_PAIRS])
        features[:, k, 0, 3] = damaging  # target -2 / -1: own side
        features[:, k, 1, 3] = damaging
    moves = features.reshape(batch, 20, n)
    return torch.cat([obs.new_zeros(batch, 7, n), moves, moves], dim=1)


class TargetAwarePolicy(MaskableActorCriticPolicy):
    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.target_gate = nn.Linear(self.mlp_extractor.latent_dim_pi,
                                     n_target_features(self.observation_space.shape[0]))
        nn.init.zeros_(self.target_gate.weight)
        nn.init.zeros_(self.target_gate.bias)
        # The parent built the optimizer before the gate existed.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _target_bonus(self, obs: torch.Tensor, latent_pi: torch.Tensor) -> torch.Tensor:
        gate = self.target_gate(latent_pi)  # (batch, F)
        a, b = (torch.einsum("bxf,bf->bx", slot_option_features(obs, s), gate) for s in range(2))
        return (a[:, :, None] + b[:, None, :]).reshape(obs.shape[0], SLOT_ACTIONS * SLOT_ACTIONS)

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        logits = self.action_net(latent_pi) + self._target_bonus(self._current_obs.float(), latent_pi)
        return self.action_dist.proba_distribution(action_logits=logits)

    # Each entry point records the raw observation for the head above.
    def forward(self, obs, deterministic=False, action_masks=None):
        self._current_obs = obs
        return super().forward(obs, deterministic, action_masks)

    def evaluate_actions(self, obs, actions, action_masks=None):
        self._current_obs = obs
        return super().evaluate_actions(obs, actions, action_masks)

    def get_distribution(self, obs, action_masks=None):
        self._current_obs = obs
        return super().get_distribution(obs, action_masks)


def _pad(old: torch.Tensor, shape) -> torch.Tensor:
    """Zero tensor of `shape` with `old` in its leading corner."""
    out = old.new_zeros(shape)
    out[tuple(slice(0, s) for s in old.shape)] = old
    return out


def upgrade(source: Path, destination: Path, observation: int | None = None) -> MaskablePPO:
    """Copy a checkpoint into a TargetAwarePolicy, optionally widening its
    observation (e.g. v5 -> v6).

    New inputs are appended after all existing features, so each widened
    tensor keeps its old values in the leading corner and zeros elsewhere:
    the first policy/value layers get zero weights for the new inputs and
    the gate gets zero rows. Weights, Adam moments (padded the same way)
    and the step counter carry over, so the upgraded model acts exactly
    like the source until it trains.
    """
    model = MaskablePPO.load(source, device="cpu")
    old = model.policy
    params = old._get_constructor_parameters()
    params["lr_schedule"] = model.lr_schedule
    space = old.observation_space
    if observation is not None:
        size = E.OBSERVATION_SIZES[observation]
        if size < space.shape[0]:
            raise ValueError("Cannot narrow an observation")
        low = np.concatenate([space.low, np.zeros(size - space.shape[0], dtype=np.float32)])
        high = np.concatenate([space.high, np.ones(size - space.shape[0], dtype=np.float32)])
        space = Box(low=low, high=high, dtype=np.float32)
        params["observation_space"] = space
    new = TargetAwarePolicy(**params)

    old_params = dict(old.named_parameters())
    state = new.state_dict()
    for name, value in old.state_dict().items():
        if name not in state:
            raise ValueError(f"Parameter {name} has no counterpart")
        state[name] = value if value.shape == state[name].shape else _pad(value, state[name].shape)
    new.load_state_dict(state)

    # Adam state is keyed by parameter position; map it by name, padding
    # moments of widened parameters.
    new_names = [n for n, _ in new.named_parameters()]
    new_shapes = {n: p.shape for n, p in new.named_parameters()}
    old_names = list(old_params)
    old_state = old.optimizer.state_dict()
    fresh = new.optimizer.state_dict()
    for index, entry in old_state["state"].items():
        name = old_names[index]
        fresh["state"][new_names.index(name)] = {
            k: (_pad(v, new_shapes[name]) if torch.is_tensor(v) and v.dim() and v.shape != new_shapes[name] else v)
            for k, v in entry.items()}
    for group, old_group in zip(fresh["param_groups"], old_state["param_groups"]):
        group.update({k: v for k, v in old_group.items() if k != "params"})
    new.optimizer.load_state_dict(fresh)

    model.policy = new
    model.policy_class = TargetAwarePolicy
    model.observation_space = space
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return model

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--observation", type=int, choices=sorted(E.OBSERVATION_SIZES),
                        help="Widen the observation to this version (appended inputs start at zero weight).")
    args = parser.parse_args()
    # Import by package path: under `python -m` this file is __main__, and
    # the saved model must reference the importable class, not __main__'s.
    from showdown_vgc_agent import target_policy

    target_policy.upgrade(args.source, args.destination, args.observation)
    print(f"Wrote {args.destination}")


if __name__ == "__main__":
    main()
