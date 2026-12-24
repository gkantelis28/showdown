"""Play move turns with the two-turn search in search/ (`play.py --search`).

The policy network still picks the team preview and replacements after a faint,
and takes over any turn the search cannot handle.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from collections import Counter
from pathlib import Path

from poke_env.player.battle_order import BattleOrder

from showdown_vgc_agent.players import PolicyPlayer

SERVER = Path(__file__).resolve().parents[2] / "search" / "server.js"
GRACE_SECONDS = 20  # on top of the thinking time, for startup and rebuilding


class _Choice(BattleOrder):
    """A choice already written in the server's own syntax."""

    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def message(self) -> str:
        return f"/choose {self._text}"


class SearchPlayer(PolicyPlayer):
    def __init__(self, *args, search_ms: int = 8000, search_log: str | None = None,
                 memory: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._search_ms = search_ms
        # What each turn's search saw and answered, so a bad move can be replayed.
        self._log = Path(search_log) if search_log else None
        # What past opponents showed; the search's set guesses learn from it.
        self._memory = str(Path(memory).resolve()) if memory else None
        self._lines: dict[str, list[str]] = {}
        self._process = None
        self._teams: list[str] = []
        self.search_counts: Counter = Counter()

    def get_next_team(self):
        # poke-env can draw the next battle's team before this one starts, so
        # keep them all and let the search match the server's request.
        team = super().get_next_team()
        if team and team not in self._teams:
            self._teams.append(team)
        return team

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0].lstrip(">")
        lines = self._lines.setdefault(tag, [])
        lines.extend("|".join(m) for m in split_messages[1:] if len(m) > 1)
        await super()._handle_battle_message(split_messages)

    def _ask(self, request: dict) -> dict:
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen(
                ["node", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8",
            )
        # A stuck search must not cost the battle: kill it, and let the network
        # play this turn. The next turn starts a fresh one.
        process = self._process
        watchdog = threading.Timer(request["budget"] / 1000 + GRACE_SECONDS, process.kill)
        watchdog.start()
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            reply = process.stdout.readline()
        except OSError:
            reply = ""
        finally:
            watchdog.cancel()
        if not reply.endswith("\n"):
            process.kill()
            process.wait()
            return {"error": "search stopped or took too long"}
        return json.loads(reply)

    async def choose_move(self, battle):
        if not any(battle.force_switch):
            request = {
                "role": battle.player_role, "teams": self._teams,
                "lines": self._lines.get(battle.battle_tag, []), "budget": self._search_ms,
                "seed": battle.turn + 1, "memory": self._memory,
            }
            # One battle at a time, so the pipe is never shared.
            reply = await asyncio.get_running_loop().run_in_executor(None, self._ask, request)
            if self._log:
                self._log.parent.mkdir(parents=True, exist_ok=True)
                with self._log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"battle": battle.battle_tag, "turn": battle.turn,
                                          "request": request, "reply": reply}) + "\n")
            if reply.get("choice") and reply["turn"] == battle.turn:
                self.search_counts["searched"] += 1
                return _Choice(reply["choice"])
            self.search_counts["fallback"] += 1
            self.logger.warning("Search unavailable on turn %s: %s", battle.turn,
                                reply.get("error", f"it saw turn {reply.get('turn')}"))
        return super().choose_move(battle)

    def _battle_finished_callback(self, battle):
        super()._battle_finished_callback(battle)
        if not self._memory:
            return
        request = {"remember": True, "role": battle.player_role, "memory": self._memory,
                   "teams": [], "lines": self._lines.pop(battle.battle_tag, [])}
        # Its own process: a search for this battle may still hold the pipe.
        try:
            done = subprocess.run(["node", str(SERVER)], input=json.dumps(request) + "\n",
                                  capture_output=True, encoding="utf-8", timeout=30)
            reply = json.loads(done.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            reply = {"error": str(error)}
        if "remembered" not in reply:
            self.logger.warning("Opponent not remembered: %s", reply.get("error"))

    def close(self) -> None:
        if self._process is not None:
            self._process.stdin.close()
            self._process.wait(timeout=30)
