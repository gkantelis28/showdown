"""Carry a checkpoint into a regulation whose vocabulary has grown.

Vocabulary IDs are append-only, so the only change a checkpoint needs is
extra rows in the item, ability and move embedding tables. Each new row
copies row 0 ("unknown"), which is what the old network saw for that ID,
so the converted policy starts out behaving exactly like the source.

Run with SVA_BATTLE_FORMAT set to the *target* regulation (the default):

    python -m showdown_vgc_agent.carry_over old.zip new.zip
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from stable_baselines3.common.save_util import load_from_zip_file, save_to_zip_file

from showdown_vgc_agent.features import ABILITY_OFFSET, ITEM_OFFSET, MOVE_OFFSET, OBSERVATION_SIZE
from showdown_vgc_agent.vocab import N_ABILITIES, N_ITEMS, N_MOVES

TABLE_SIZES = {"item_embedding": N_ITEMS, "ability_embedding": N_ABILITIES,
               "move_embedding": N_MOVES}


def _grow(tensor: torch.Tensor, rows: int, fill: torch.Tensor) -> torch.Tensor:
    return torch.cat([tensor, fill.to(tensor).expand(rows - tensor.shape[0], -1)])


def widen(params: dict, sizes: dict[str, int] = TABLE_SIZES) -> dict[str, tuple[int, int]]:
    """Grow the embedding tables in SB3 ``params`` in place.

    Also pads the matching Adam moments with zeros so training can resume.
    Returns {table: (old_rows, new_rows)}.
    """
    changed, old_shapes = {}, {}
    state = params["policy"]
    for key, weight in state.items():
        table = next((t for t in sizes if key.endswith(f"{t}.weight")), None)
        if table is None:
            continue
        old, new = weight.shape[0], sizes[table]
        if old > new:
            raise ValueError(f"{key} has {old} rows but the target vocabulary has only {new}")
        if old < new:
            changed[table] = (old, new)
            old_shapes[tuple(weight.shape)] = new
            state[key] = _grow(weight, new, weight[:1])
    for slot in params.get("policy.optimizer", {}).get("state", {}).values():
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            moment = slot.get(name)
            if moment is not None and tuple(moment.shape) in old_shapes:
                slot[name] = _grow(moment, old_shapes[tuple(moment.shape)],
                                   torch.zeros_like(moment[:1]))
    return changed


def raise_bounds(space) -> None:
    """Raise the saved Box's vocabulary-index limits to the target sizes.

    Training refuses to resume unless they equal the environment's.
    """
    space.high[ITEM_OFFSET:ABILITY_OFFSET] = N_ITEMS - 1
    space.high[ABILITY_OFFSET:MOVE_OFFSET] = N_ABILITIES - 1
    space.high[MOVE_OFFSET:OBSERVATION_SIZE] = N_MOVES - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    data, params, variables = load_from_zip_file(args.source, device="cpu")
    changed = widen(params)
    raise_bounds(data["observation_space"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_to_zip_file(args.output, data=data, params=params, pytorch_variables=variables)
    print(f"Wrote {args.output}; grew {changed or 'nothing'}")


if __name__ == "__main__":
    main()
