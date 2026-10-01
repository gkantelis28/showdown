import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from showdown_vgc_agent import envs as E
from showdown_vgc_agent.audit_report import mirror_joint, mirror_observation, mirror_slot_action
from showdown_vgc_agent.features import VGCFeaturesExtractor
from showdown_vgc_agent.joint_actions import N_ACTIONS
from showdown_vgc_agent.target_policy import TargetAwarePolicy, slot_option_features

OWN_A = E._GLOBAL


def observation_with_move(slot_start, k, bp, eff_a, eff_b, spread=0.0):
    obs = np.zeros(E.OBSERVATION_SIZE, dtype=np.float32)
    base = slot_start + k * E._MOVE_SLOT
    obs[base], obs[base + 1], obs[base + 6] = bp, 1.0, spread
    obs[base + E.N_MOVE_PROPS], obs[base + E.N_MOVE_PROPS + 1] = eff_a / 4, eff_b / 4
    return obs


def test_option_features_follow_the_action_encoding():
    # Slot a, move 1: super effective on foe a, no effect on foe b.
    obs = torch.tensor(observation_with_move(OWN_A, 1, 0.6, 2.0, 0.0))[None]
    phi = slot_option_features(obs, 0)[0]
    at_foe_a, at_foe_b = 7 + 5 * 1 + 3, 7 + 5 * 1 + 4
    assert phi[at_foe_a, 0] > 0 and phi[at_foe_a, 1] > 0 and phi[at_foe_a, 2] == 0
    assert phi[at_foe_b, 0] == 0 and phi[at_foe_b, 1] < 0 and phi[at_foe_b, 2] == 1
    assert torch.equal(phi[at_foe_a + 20], phi[at_foe_a])  # Mega twin
    assert phi[7 + 5 * 1 + 0, 3] == 1  # damaging move aimed at our own side
    assert not phi[:7].any() and not slot_option_features(obs, 1).any()


def test_spread_feature_uses_both_foes():
    obs = torch.tensor(observation_with_move(OWN_A, 0, 0.6, 2.0, 1.0, spread=1.0))[None]
    phi = slot_option_features(obs, 0)[0]
    assert phi[7 + 2, 4] > 0 and phi[7 + 3, 4] == 0


def _policies():
    space = Box(0, 1000, shape=(E.OBSERVATION_SIZE,), dtype=np.float32)
    kwargs = dict(observation_space=space, action_space=Discrete(N_ACTIONS), lr_schedule=lambda _: 3e-4,
                  net_arch=[32, 16], features_extractor_class=VGCFeaturesExtractor)
    torch.manual_seed(0)
    old = MaskableActorCriticPolicy(**kwargs)
    new = TargetAwarePolicy(**kwargs)
    new.load_state_dict(old.state_dict(), strict=False)
    return old, new


def test_zero_gate_is_identical_and_gate_is_trainable():
    old, new = _policies()
    obs = torch.tensor(np.stack([observation_with_move(OWN_A, k % 4, 0.5, 2.0, 0.5) for k in range(6)]))
    with torch.no_grad():
        assert torch.allclose(old.get_distribution(obs).distribution.probs,
                              new.get_distribution(obs).distribution.probs)
    assert any(p is new.target_gate.weight for g in new.optimizer.param_groups for p in g["params"])
    _, log_prob, _ = new.evaluate_actions(obs, torch.full((6,), 7 + 3))
    log_prob.sum().backward()
    assert new.target_gate.bias.grad.abs().sum() > 0


def test_mirror_is_an_involution():
    assert all(mirror_slot_action(mirror_slot_action(a)) == a for a in range(47))
    assert mirror_slot_action(7 + 3) == 7 + 4 and mirror_slot_action(7 + 2) == 7 + 2
    assert all(mirror_joint(mirror_joint(a)) == a for a in range(0, N_ACTIONS, 37))
    obs = np.random.default_rng(0).random(E.OBSERVATION_SIZE).astype(np.float32)
    assert np.array_equal(mirror_observation(mirror_observation(obs)), obs)


def test_v6_hp_feature_and_extractor_width():
    obs = np.concatenate([observation_with_move(OWN_A, 0, 0.6, 1.0, 1.0),
                          np.zeros(E.N_POSITION, dtype=np.float32)])
    foe_b_hp = E.POSITION_OFFSET + 3 * E._POSITION_MON + 1
    obs[foe_b_hp] = 0.25
    phi = slot_option_features(torch.tensor(obs)[None], 0)[0]
    assert phi.shape == (47, 6)
    assert phi[7 + 4, 5] == 0.25 and phi[7 + 3, 5] == 0
    v5 = VGCFeaturesExtractor(Box(0, 1000, shape=(E.OBSERVATION_SIZE,), dtype=np.float32))
    v6 = VGCFeaturesExtractor(Box(0, 1000, shape=(E.OBSERVATION_SIZES[6],), dtype=np.float32))
    assert v6.features_dim == v5.features_dim + E.N_POSITION
    out = v6(torch.tensor(obs)[None])
    assert out.shape == (1, v6.features_dim) and out[0, -E.N_POSITION:].tolist()[13] == 0.25


def test_widening_upgrade_preserves_the_policy(tmp_path):
    import gymnasium as gym
    from sb3_contrib import MaskablePPO
    from showdown_vgc_agent.target_policy import upgrade

    class Dummy(gym.Env):
        observation_space = Box(0, 1000, shape=(E.OBSERVATION_SIZE,), dtype=np.float32)
        action_space = Discrete(N_ACTIONS)

    model = MaskablePPO(TargetAwarePolicy, Dummy(), n_steps=64, policy_kwargs=dict(
        net_arch=[32, 16], features_extractor_class=VGCFeaturesExtractor))
    with torch.no_grad():
        model.policy.target_gate.bias[:] = torch.arange(5.0)
    source = tmp_path / "v5.zip"
    model.save(source)
    widened = upgrade(source, tmp_path / "v6.zip", observation=6).policy
    obs = torch.tensor(np.stack([observation_with_move(OWN_A, k % 4, 0.5, 2.0, 0.5) for k in range(4)]))
    extra = torch.rand(4, E.N_POSITION)
    with torch.no_grad():
        before = model.policy.get_distribution(obs).distribution.probs
        after = widened.get_distribution(torch.cat([obs, extra], dim=1)).distribution.probs
    assert widened.observation_space.shape == (E.OBSERVATION_SIZES[6],)
    assert tuple(widened.target_gate.weight.shape)[0] == 6
    assert torch.allclose(before, after, atol=1e-6)

def test_v7_damage_features_follow_the_block():
    obs = np.concatenate([observation_with_move(OWN_A, 2, 0.6, 1.0, 1.0, spread=1.0),
                          np.zeros(E.N_DAMAGE, dtype=np.float32)])
    i = E.DAMAGE_OFFSET + 0 * 8 + 2 * 2  # slot a, move 2
    obs[i], obs[i + 1] = 0.3, 0.6                                 # vs foe a, foe b
    obs[i + E._DAMAGE_PAIRS], obs[i + 1 + E._DAMAGE_PAIRS] = 0.0, 1.0  # KO only foe b
    phi = slot_option_features(torch.tensor(obs)[None], 0)[0]
    assert phi.shape == (47, 7)
    at_a, at_b, spread = 7 + 5 * 2 + 3, 7 + 5 * 2 + 4, 7 + 5 * 2 + 2
    assert torch.isclose(phi[at_a, 5], torch.tensor(0.3)) and phi[at_a, 6] == 0
    assert torch.isclose(phi[at_b, 5], torch.tensor(0.6)) and phi[at_b, 6] == 1
    assert torch.isclose(phi[spread, 5], torch.tensor(0.9)) and phi[spread, 6] == 1
    assert torch.equal(phi[at_b + 20], phi[at_b])
