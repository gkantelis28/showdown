"""Resumable warmup -> self-play -> held-out evaluation campaign."""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager

from sb3_contrib import MaskablePPO

from showdown_vgc_agent.config import BATTLE_FORMAT


@contextmanager
def campaign_lock(directory):
    """OS-held lock releases on crashes; a second runner cannot overwrite work."""
    with (directory / ".runner.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another campaign is using {directory}") from error
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_logged(arguments: list[str], log: Path) -> None:
    print(f"Running {' '.join(arguments)}\nLog: {log}", flush=True)
    with log.open("a", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-u", "-m", *arguments],
            stdout=output, stderr=subprocess.STDOUT, check=True)


def saved_steps(path: Path) -> int:
    return MaskablePPO.load(path, device="cpu").num_timesteps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models/mc_campaign"))
    parser.add_argument("--warmup-steps", type=int, default=2_000_000)
    parser.add_argument("--round-steps", type=int, default=500_000)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--battles", type=int, default=1000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--server-ports", default="8010")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.warmup_steps, args.round_steps, args.battles, args.n_envs) < 1 or args.rounds < 0:
        parser.error("step budgets, battles and n-envs must be positive; rounds nonnegative")
    args.directory.mkdir(parents=True, exist_ok=True)
    with campaign_lock(args.directory):
        run_campaign(args)


def run_campaign(args):
    config = {**vars(args), "directory": str(args.directory.resolve()), "format": BATTLE_FORMAT}
    # Rounds can be extended; changing a benchmark/training protocol requires
    # a new directory so completed results never silently mean something else.
    protocol = {k: v for k, v in config.items() if k != "rounds"}
    config_path = args.directory / "protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != protocol:
        raise ValueError("Campaign settings changed. Use a new directory or the original settings.")
    config_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    previous = None
    for round_index in range(args.rounds + 1):
        name = f"round_{round_index:03d}"
        model = args.directory / f"{name}.zip"
        target_file = args.directory / f"{name}.target.json"
        if target_file.exists():
            target = json.loads(target_file.read_text())["steps"]
        else:
            target = args.warmup_steps if previous is None else saved_steps(previous) + args.round_steps
            target_file.write_text(json.dumps({"steps": target}), encoding="utf-8")
        source = model if model.exists() else previous
        completed = saved_steps(source) if source is not None else 0
        if completed < target:
            command = ["showdown_vgc_agent.train", "--opponent", "heuristic" if round_index == 0 else "self",
                "--team", "pool:train", "--opponent-team", "pool:train",
                "--n-envs", str(args.n_envs), "--server-ports", args.server_ports,
                "--seed", str(args.seed + round_index), "--learning-rate", "0.0003",
                "--league-dir", str(args.directory / "league"),
                "--timesteps", str(target - completed), "--save-path", str(model.with_suffix(""))]
            if source is not None:
                command += ["--load", str(source)]
            run_logged(command, args.directory / f"{name}.train.log")
        for opponent in ("heuristic", "max_damage"):
            report = args.directory / f"{name}.{opponent}.json"
            if report.exists():
                continue
            run_logged(["showdown_vgc_agent.play", str(model), "--vs", opponent,
                "--team", "pool:eval", "--opponent-team", "pool:eval",
                "--server-port", args.server_ports.split(",")[0],
                "--seed", str(args.seed), "--battles", str(args.battles),
                "--report", str(report)], args.directory / f"{name}.{opponent}.log")
        previous = model
        print(f"Completed {name}; model and both held-out reports saved.", flush=True)


if __name__ == "__main__":
    main()
