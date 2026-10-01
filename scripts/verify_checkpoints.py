"""Check that a training continuation made finite parameter updates."""
import argparse
import json
from pathlib import Path
import torch
from sb3_contrib import MaskablePPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = MaskablePPO.load(args.before, device="cpu")
    after = MaskablePPO.load(args.after, device="cpu")
    old = dict(before.policy.named_parameters())
    changed, largest_change = 0, 0.0
    for name, param in after.policy.named_parameters():
        assert torch.isfinite(param).all(), f"Nonfinite parameter: {name}"
        delta = param.detach() - old[name].detach()
        changed += int(torch.count_nonzero(delta))
        largest_change = max(largest_change, float(delta.abs().max()))
    assert after.num_timesteps > before.num_timesteps
    assert after._n_updates > before._n_updates and changed > 0
    report = {"before": args.before, "after": args.after,
        "before_steps": before.num_timesteps, "after_steps": after.num_timesteps,
        "before_updates": before._n_updates, "after_updates": after._n_updates,
        "changed_parameters": changed, "max_abs_parameter_change": largest_change,
        "all_parameters_finite": True, "observation_size": list(after.observation_space.shape),
        "action_count": int(after.action_space.n)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
