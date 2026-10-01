"""Evaluate and compare the target-aware branch (models/target_branch/experiment.json).

    python -m showdown_vgc_agent.target_experiment eval incumbent_rerun models/mc_campaign/round_008.zip --port 8021
    python -m showdown_vgc_agent.target_experiment eval target models/target_branch/target.zip --port 8021
    python -m showdown_vgc_agent.target_experiment compare

Evaluation reuses followup.evaluate, i.e. exactly the schedule that
produced the Sep 27 incumbent/control numbers: seeds 303 and 404, 1,000
games per opponent/mode/seed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from showdown_vgc_agent.followup import evaluate, write_json

DIRECTORY = Path("models/target_branch")
SEEDS = [303, 404]
FOLLOWUP = Path("models/mc_followup/comparison.json")


def two_proportion_p(w1, n1, w2, n2) -> float:
    pooled = (w1 + w2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (w1 / n1 - w2 / n2) / se if se else 0.0
    return math.erfc(abs(z) / math.sqrt(2))


def compare() -> dict:
    results = json.loads((DIRECTORY / "evaluations.json").read_text())
    previous = json.loads(FOLLOWUP.read_text())
    table = {"incumbent_sep27": previous["incumbent"], "control_sep27": previous["control"], **results}
    branch = table["target"]
    tests = {}
    for other in ("incumbent_sep27", "incumbent_rerun", "control_sep27"):
        if other not in table:
            continue
        tests[other] = {}
        for cell, b in branch.items():
            o = table[other][cell]
            tests[other][cell] = {"difference": round(b["win_rate"] - o["win_rate"], 4),
                                  "p_two_sided": round(two_proportion_p(b["wins"], b["games"], o["wins"], o["games"]), 4)}
    primary = "heuristic/deterministic"
    guard = "max_damage/deterministic"
    beats = all(tests[o][primary]["difference"] > 0 and tests[o][primary]["p_two_sided"] < 0.05
                for o in ("incumbent_sep27", "control_sep27") if o in tests)
    no_drop = all(not (tests[o][guard]["difference"] < 0 and tests[o][guard]["p_two_sided"] < 0.05) for o in tests)
    verdict = "improvement demonstrated" if beats and no_drop else "no demonstrated improvement"
    summary = {"table": table, "tests": tests, "verdict": verdict,
               "rule": "beat incumbent and control on deterministic heuristic at p<0.05, no significant max_damage drop"}
    write_json(DIRECTORY / "comparison.json", summary)
    return summary


def pair(treatment: str, control: str) -> dict:
    """Two-proportion tests of one evaluated label against another, per cell."""
    results = json.loads((DIRECTORY / "evaluations.json").read_text())
    rows = {}
    for cell, b in results[treatment].items():
        o = results[control][cell]
        rows[cell] = {"treatment": b["win_rate"], "control": o["win_rate"],
                      "difference": round(b["win_rate"] - o["win_rate"], 4),
                      "p_two_sided": two_proportion_p(b["wins"], b["games"], o["wins"], o["games"])}
    return {"treatment": treatment, "control": control, "cells": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("label")
    ev.add_argument("model", type=Path)
    ev.add_argument("--port", type=int, default=8021)
    ev.add_argument("--opponents", default="heuristic,max_damage")
    ev.add_argument("--deterministic-only", action="store_true")
    sub.add_parser("compare")
    pr = sub.add_parser("pair")
    pr.add_argument("treatment")
    pr.add_argument("control")
    args = parser.parse_args()
    if args.command == "eval":
        directory = (DIRECTORY / "eval").resolve()
        directory.mkdir(parents=True, exist_ok=True)
        result = evaluate(directory, args.label, args.model.resolve(), SEEDS, args.port,
                          opponents=args.opponents.split(","),
                          modes=(False,) if args.deterministic_only else (False, True))
        path = DIRECTORY / "evaluations.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        results[args.label] = {**results.get(args.label, {}), **result}
        write_json(path, results)
        print(json.dumps(result, indent=2))
    elif args.command == "pair":
        print(json.dumps(pair(args.treatment, args.control), indent=2))
    else:
        print(json.dumps(compare(), indent=2))


if __name__ == "__main__":
    main()
