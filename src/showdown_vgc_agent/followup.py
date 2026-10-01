"""Checkpoint confirmation and a controlled learning-rate experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from showdown_vgc_agent.campaign import campaign_lock, run_logged, saved_steps
from showdown_vgc_agent.play import wilson_interval


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def aggregate(reports):
    wins = sum(r["wins"] for r in reports)
    games = sum(r["finished"] for r in reports)
    return dict(wins=wins, games=games, win_rate=wins / games,
                wilson_95=wilson_interval(wins, games))


def select_checkpoint(results):
    # Predeclared ranking: deterministic heuristic results, then max damage.
    return max(sorted(results), key=lambda name: (
        results[name]["heuristic/deterministic"]["win_rate"],
        results[name]["max_damage/deterministic"]["win_rate"]))


def evaluate(directory, label, model, seeds, port,
             opponents=("heuristic", "max_damage"), modes=(False, True)):
    result = {}
    for opponent in opponents:
        for stochastic in modes:
            mode = "sampled" if stochastic else "deterministic"
            reports = []
            for seed in seeds:
                name = f"{label}.{opponent}.{mode}.{seed}"
                report = directory / f"{name}.json"
                if not report.exists():
                    command = ["showdown_vgc_agent.play", str(model), "--vs", opponent,
                               "--team", "pool:eval", "--opponent-team", "pool:eval",
                               "--seed", str(seed), "--battles", "1000", "--timeout", "600",
                               "--server-port", str(port), "--report", str(report)]
                    if stochastic:
                        command.append("--stochastic")
                    run_logged(command, directory / f"{name}.log")
                data = json.loads(report.read_text())
                if data["finished"] != 1000 or data["seed"] != seed or data["vs"] != opponent or data["stochastic"] != stochastic:
                    raise ValueError(f"Incomplete or incompatible evaluation: {report}")
                reports.append(data)
            result[f"{opponent}/{mode}"] = aggregate(reports)
    return result


def run(directory, port):
    source = Path("models/mc_campaign").resolve()
    candidates = {f"round_{i:03d}": source / f"round_{i:03d}.zip" for i in (0, 5, 8, 9, 10)}
    plan = dict(candidates={name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                            for name, path in candidates.items()},
                selection_seeds=[101, 202], final_seeds=[303, 404], battles=1000,
                branch_steps=250000, train_seed=410, rates={"control": 0.0003, "lower_lr": 0.0001},
                ranking="deterministic heuristic win rate; max_damage breaks ties",
                note="Same development roster holdout; new sampling seeds, not a new roster split. One training seed.")
    with campaign_lock(directory):
        plan_path = directory / "experiment.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("Experiment inputs changed; use a new directory")
        write_json(plan_path, plan)
        results = {}
        for name, model in candidates.items():
            write_json(directory / "progress.json", dict(stage="confirmation", checkpoint=name))
            results[name] = evaluate(directory, name, model, plan["selection_seeds"], port)
            write_json(directory / "confirmation.json", results)
        winner = select_checkpoint(results)
        base = candidates[winner]
        write_json(directory / "selected.json", dict(checkpoint=winner, model=str(base),
                                                     ranking=plan["ranking"]))
        target = saved_steps(base) + plan["branch_steps"]
        final_models = {"incumbent": base}
        for branch, rate in plan["rates"].items():
            model = directory / f"{branch}.zip"
            load = model if model.exists() else base
            completed = saved_steps(load)
            write_json(directory / "progress.json", dict(stage="training", branch=branch, target=target))
            if completed < target:
                run_logged(["showdown_vgc_agent.train", "--load", str(load), "--opponent", "self",
                            "--team", "pool:train", "--opponent-team", "pool:train",
                            "--n-envs", "4", "--server-ports", str(port), "--seed", "410",
                            "--learning-rate", str(rate), "--timesteps", str(target - completed),
                            "--league-dir", str(directory / f"{branch}_league"),
                            "--save-path", str(model.with_suffix(""))], directory / f"{branch}.train.log")
            final_models[branch] = model
        final = {}
        for name, model in final_models.items():
            write_json(directory / "progress.json", dict(stage="final_evaluation", model=name))
            final[name] = evaluate(directory, "final_" + name, model, plan["final_seeds"], port)
            write_json(directory / "comparison.json", final)
        write_json(directory / "progress.json", dict(stage="completed", selected_checkpoint=winner,
                   note="Review comparison.json before promotion; no model automatically replaces the incumbent."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--server-port", type=int, default=8010)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    run(args.directory.resolve(), args.server_port)


if __name__ == "__main__":
    main()
