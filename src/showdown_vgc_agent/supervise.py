"""Run a saved campaign with an owned simulator and bounded crash recovery."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

from showdown_vgc_agent.campaign import campaign_lock


def recovery_allowed(server_code, campaign_code, restarts, limit):
    # A policy/parser failure needs investigation, not an endless retry loop.
    return server_code is not None and campaign_code != 0 and restarts < limit


def stop_owned(process):
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        process.terminate()
    process.wait(timeout=30)


def run(directory, server_dir, max_restarts=3, rounds=10, workflow="campaign"):
    protocol = json.loads((directory / "protocol.json").read_text())
    ports = str(protocol["server_ports"]).split(",")
    if len(ports) != 1:
        raise ValueError("This supervisor currently owns one simulator port")
    port = int(ports[0])
    runtime = directory / "supervisor"
    runtime.mkdir(exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    status = {"supervisor_pid": os.getpid(), "port": port, "restarts": 0}

    def publish(state, **extra):
        status.update(state=state, updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        temporary = runtime / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
        temporary.replace(runtime / "status.json")

    arguments = [sys.executable, "-u", "-m", "showdown_vgc_agent.campaign",
                 "--directory", str(directory)]
    if workflow == "campaign":
        for key in ("warmup_steps", "round_steps", "battles", "n_envs", "server_ports", "seed"):
            arguments += ["--" + key.replace("_", "-"), str(protocol[key])]
        arguments += ["--rounds", str(rounds)]
    if workflow == "followup":
        arguments = [sys.executable, "-u", "-m", "showdown_vgc_agent.followup",
                     "--directory", str(directory), "--server-port", str(port)]
    if workflow == "league":
        # league.py reads its frozen settings from protocol.json on resume.
        arguments = [sys.executable, "-u", "-m", "showdown_vgc_agent.league",
                     "--directory", str(directory), "--rounds", str(protocol["rounds"])]
    server = campaign = None
    with campaign_lock(runtime):
        try:
            while True:
                # Never attach to or terminate somebody else's simulator.
                with socket.socket() as probe:
                    probe.settimeout(1)
                    if probe.connect_ex(("127.0.0.1", port)) == 0:
                        raise RuntimeError(f"Port {port} is already in use; refusing to start another server")
                with (runtime / "server.log").open("a", encoding="utf-8") as server_log:
                    server = subprocess.Popen(["node", "pokemon-showdown", "start", "--no-security", str(port)],
                        cwd=server_dir, stdout=server_log, stderr=subprocess.STDOUT, creationflags=flags)
                    publish("starting_server", server_pid=server.pid)
                    deadline = time.monotonic() + 60
                    while True:
                        if server.poll() is not None:
                            raise RuntimeError(f"Simulator failed during startup: {server.returncode}")
                        with socket.socket() as probe:
                            probe.settimeout(1)
                            if probe.connect_ex(("127.0.0.1", port)) == 0:
                                break
                        if time.monotonic() > deadline:
                            raise TimeoutError("Simulator did not open its port within 60 seconds")
                        time.sleep(1)
                    with (runtime / "campaign.log").open("a", encoding="utf-8") as campaign_log:
                        campaign = subprocess.Popen(arguments, stdout=campaign_log,
                            stderr=subprocess.STDOUT, creationflags=flags)
                        lost_at = None
                        while campaign.poll() is None:
                            server_code = server.poll()
                            if server_code is not None:
                                lost_at = lost_at or time.monotonic()
                                # Give the learner's timeout/save handler time to finish.
                                if time.monotonic() - lost_at > 180:
                                    stop_owned(campaign)
                            publish("running" if server_code is None else "server_lost",
                                    campaign_pid=campaign.pid, server_exit_code=server_code)
                            time.sleep(5)
                    campaign_code, server_code = campaign.returncode, server.poll()
                    if campaign_code == 0:
                        publish("completed", campaign_exit_code=0)
                        return
                    if not recovery_allowed(server_code, campaign_code, status["restarts"], max_restarts):
                        raise RuntimeError(f"Campaign exited {campaign_code}; simulator exit={server_code}; see logs")
                    status["restarts"] += 1
                    publish("restarting", campaign_exit_code=campaign_code)
                    time.sleep(5)
        except BaseException as error:
            publish("failed", error=str(error))
            raise
        finally:
            stop_owned(campaign)
            stop_owned(server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models/mc_campaign"))
    parser.add_argument("--server-dir", type=Path, default=Path("vendor/pokemon-showdown"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--workflow", choices=["campaign", "followup", "league"], default="campaign")
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("rounds must be nonnegative")
    run(args.directory.resolve(), args.server_dir.resolve(), rounds=args.rounds, workflow=args.workflow)


if __name__ == "__main__":
    main()
