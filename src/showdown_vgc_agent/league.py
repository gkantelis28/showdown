"""Long self-play league with champion promotion gates.

    python -m showdown_vgc_agent.league --directory models/league_run \
        --start models/target_branch/target.zip --round-steps 500000 --rounds 20 \
        --server-port 8030

Or supervised (owned simulator, crash recovery):
    python -m showdown_vgc_agent.supervise --workflow league --directory models/league_run

Each round trains from the previous round (league of rolling snapshots plus
every champion so far), then:

- scripted benchmarks: 1,000 deterministic games each vs heuristic and
  max_damage on a fixed team sequence, so rounds are comparable;
- head-to-head vs the current champion: 1,000 deterministic games in two
  halves with sides swapped, so neither model keeps the other's team draws;
- a 200-battle behaviour audit (targeting, immunities, switching, Protect),
  so a regression like round 8's untrained targeting is visible per round.

A round is promoted to champion when its head-to-head 95% Wilson lower
bound is above 50% and neither scripted score is significantly worse than
the champion's (one-sided p < 0.05). A round that is clearly worse (upper
bound below 50%) is rolled back: the next round trains from the champion.
Training stops after `patience` consecutive rounds without a promotion.

Every artifact is a file named by round, so the run resumes where it
stopped; settings are frozen in protocol.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from showdown_vgc_agent.audit_report import load_jsonl, move_choices, targeting
from showdown_vgc_agent.campaign import campaign_lock, run_logged, saved_steps
from showdown_vgc_agent.config import BATTLE_FORMAT
from showdown_vgc_agent.followup import write_json
from showdown_vgc_agent.play import wilson_interval

EVAL_SEED = 303
AUDIT_SEED = 505
MAX_FIXED_CHAMPIONS = 6


def one_sided_worse(w1, n1, w2, n2) -> bool:
    """Is rate 1 significantly below rate 2 (one-sided p < 0.05)?"""
    pooled = (w1 + w2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return se > 0 and (w1 / n1 - w2 / n2) / se < -1.645


def decide(h2h_wins, h2h_games, candidate, champion) -> str:
    low, high = wilson_interval(h2h_wins, h2h_games)
    regressed = any(one_sided_worse(candidate[o]["wins"], candidate[o]["finished"],
                                    champion[o]["wins"], champion[o]["finished"])
                    for o in ("heuristic", "max_damage"))
    if low > 0.5 and not regressed:
        return "promote"
    if high < 0.5:
        return "rollback"
    return "keep_training"


class League:
    def __init__(self, directory: Path, protocol: dict):
        self.dir = directory
        self.p = protocol
        self.port = str(protocol["server_port"])

    def play(self, model, name, *extra, battles):
        report = self.dir / f"{name}.json"
        if not report.exists():
            run_logged(["showdown_vgc_agent.play", str(model), "--team", "pool:eval",
                        "--opponent-team", "pool:eval", "--seed", str(EVAL_SEED),
                        "--battles", str(battles), "--timeout", str(max(600, battles)),
                        "--server-port", self.port, "--report", str(report), *extra],
                       self.dir / f"{name}.log")
        data = json.loads(report.read_text())
        if data["finished"] != battles:
            raise ValueError(f"Incomplete benchmark {report}")
        return data

    def scripted(self, model, name):
        return {o: self.play(model, f"{name}.{o}", "--vs", o, battles=self.p["battles"])
                for o in ("heuristic", "max_damage")}

    def head_to_head(self, model, champion, name):
        half = self.p["battles"] // 2
        a = self.play(model, f"{name}.h2h_a", "--vs-model", str(champion), battles=half)
        b = self.play(champion, f"{name}.h2h_b", "--vs-model", str(model), battles=half)
        return a["wins"] + (b["finished"] - b["wins"]), a["finished"] + b["finished"]

    def behaviour(self, model, name):
        out = self.dir / f"{name}.audit"
        summary = out / "summary.json"
        if not summary.exists():
            run_logged(["showdown_vgc_agent.audit", str(model), "--vs", "heuristic",
                        "--battles", str(self.p["audit_battles"]), "--seed", str(AUDIT_SEED),
                        "--server-port", self.port, "--out", str(out)], self.dir / f"{name}.audit.log")
        decisions = [d for d in load_jsonl(out / "decisions.jsonl") if d["side"] == "policy"]
        t, m = targeting(decisions), move_choices(decisions)
        return {"win_rate": json.loads(summary.read_text())["win_rate"],
                "more_effective_foe": t["targets_more_effective_foe"]["rate"],
                "into_immune": t["attacks_into_immune_foe"]["rate"],
                "lower_hp_foe_gap_50": t["targets_lower_hp_foe_gap_50"]["rate"],
                "voluntary_switch": m["voluntary_switch"]["rate"],
                "protect": m["protect"]["rate"],
                "protect_after_protect": m["protect_after_protect"]["rate"]}

    def train(self, source, name, index, champions):
        model = self.dir / f"{name}.zip"
        target_file = self.dir / f"{name}.target.json"
        if not target_file.exists():
            write_json(target_file, {"steps": saved_steps(source) + self.p["round_steps"], "source": str(source)})
        target = json.loads(target_file.read_text())
        load = model if model.exists() else Path(target["source"])
        remaining = target["steps"] - saved_steps(load)
        if remaining > 0:
            run_logged(["showdown_vgc_agent.train", "--load", str(load), "--opponent", "self",
                        "--team", "pool:train", "--opponent-team", "pool:train",
                        "--n-envs", str(self.p["n_envs"]), "--server-ports", self.port,
                        "--seed", str(self.p["seed"] + index), "--learning-rate", str(self.p["learning_rate"]),
                        "--n-epochs", "4", "--target-kl", "0.03",
                        "--league-dir", str(self.dir / "league"),
                        "--league-fixed", ",".join(str(c) for c in champions[-MAX_FIXED_CHAMPIONS:]),
                        "--timesteps", str(remaining), "--save-path", str(model.with_suffix(""))],
                       self.dir / f"{name}.train.log")
        return model

    def run(self):
        start = Path(self.p["start"])
        champion = start
        champions = [start]
        champion_scores = self.scripted(start, "start")
        source = start
        history = []
        stale = 0
        for index in range(self.p["rounds"]):
            name = f"round_{index:03d}"
            decision_file = self.dir / f"{name}.decision.json"
            if decision_file.exists():
                record = json.loads(decision_file.read_text())
            else:
                model = self.train(source, name, index, champions)
                scores = self.scripted(model, name)
                wins, games = self.head_to_head(model, champion, name)
                behaviour = self.behaviour(model, name)
                verdict = decide(wins, games, scores, champion_scores)
                record = {"round": index, "model": str(model), "steps": saved_steps(model),
                          "champion_before": str(champion), "verdict": verdict,
                          "h2h": {"wins": wins, "games": games, "rate": wins / games,
                                  "wilson_95": wilson_interval(wins, games)},
                          "heuristic": scores["heuristic"]["win_rate"],
                          "max_damage": scores["max_damage"]["win_rate"],
                          "champion_heuristic": champion_scores["heuristic"]["win_rate"],
                          "champion_max_damage": champion_scores["max_damage"]["win_rate"],
                          "behaviour": behaviour}
                write_json(decision_file, record)
            model = Path(record["model"])
            if record["verdict"] == "promote":
                champion, champion_scores = model, self.scripted(model, name)
                champions.append(model)
                stale = 0
            else:
                stale += 1
            source = champion if record["verdict"] == "rollback" else model
            history.append(record)
            write_json(self.dir / "status.json", {
                "champion": str(champion), "rounds_completed": index + 1, "rounds_without_promotion": stale,
                "history": [{k: r[k] for k in ("round", "steps", "verdict", "h2h", "heuristic", "max_damage")}
                            | {"behaviour": r["behaviour"]} for r in history]})
            print(f"{name}: {record['verdict']} (h2h {record['h2h']['rate']:.1%}, "
                  f"heuristic {record['heuristic']:.1%}, max_damage {record['max_damage']:.1%})", flush=True)
            if stale >= self.p["patience"]:
                print(f"No promotion in {stale} rounds; stopping.", flush=True)
                break
        return champion


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--round-steps", type=int, default=500_000)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--battles", type=int, default=1000)
    parser.add_argument("--audit-battles", type=int, default=200)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--server-port", type=int, default=8030)
    parser.add_argument("--seed", type=int, default=600)
    parser.add_argument("--init-only", action="store_true",
                        help="Write protocol.json and exit (then run it under supervise --workflow league).")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / "protocol.json"
    if path.exists():
        # Resume: the saved settings govern; only the round budget may grow.
        protocol = json.loads(path.read_text())
        protocol["rounds"] = max(protocol["rounds"], args.rounds)
    else:
        if args.start is None:
            parser.error("--start is required for a new league")
        protocol = {k: v for k, v in vars(args).items() if k not in ("directory", "init_only")}
        protocol.update(start=str(args.start.resolve()), format=BATTLE_FORMAT,
                        server_ports=str(args.server_port), eval_seed=EVAL_SEED, audit_seed=AUDIT_SEED)
    if protocol["battles"] % 2:
        parser.error("battles must be even (head-to-head is played in two halves)")
    with campaign_lock(args.directory):
        write_json(path, protocol)
        if not args.init_only:
            League(args.directory.resolve(), protocol).run()


if __name__ == "__main__":
    main()
