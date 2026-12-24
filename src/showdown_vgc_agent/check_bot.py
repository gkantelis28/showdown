"""Log in to public Showdown once and say whether the account is flagged as a bot.

Reads SHOWDOWN_USERNAME and SHOWDOWN_PASSWORD. It only logs in: it does not
search, challenge or chat.

The server turns ``allowLadderBots`` on at login for accounts registered as
bots. It is off on a new account unless its owner opted in to facing bots.
"""

import asyncio
import json
import os

import requests
import websockets
from poke_env import ShowdownServerConfiguration as SERVER


async def check(name: str, password: str) -> bool:
    async with websockets.connect(SERVER.websocket_url) as socket:
        logged_in = False
        async for message in socket:
            for line in str(message).split("\n"):
                parts = line.split("|")
                if len(parts) < 2:
                    continue
                if parts[1] == "challstr" and not logged_in:
                    reply = requests.post(
                        SERVER.authentication_url,
                        data={
                            "act": "login",
                            "name": name,
                            "pass": password,
                            "challstr": "|".join(parts[2:]),
                        },
                        timeout=10.0,
                    )
                    answer = json.loads(reply.text[1:])
                    if not answer.get("curuser", {}).get("loggedin"):
                        raise SystemExit("Login failed: check the name and password.")
                    await socket.send(f"|/trn {name},0,{answer['assertion']}")
                    logged_in = True
                elif parts[1] == "updateuser" and parts[3] == "1":
                    # The settings JSON is the last field; guests are skipped above.
                    if not parts[2].strip().lower().startswith("guest"):
                        return bool(json.loads(parts[5]).get("allowLadderBots"))
                elif parts[1] == "nametaken":
                    raise SystemExit(f"Login rejected: {'|'.join(parts[2:])}")
    raise SystemExit("The server closed the connection before logging in.")


def main() -> None:
    name = os.environ.get("SHOWDOWN_USERNAME")
    password = os.environ.get("SHOWDOWN_PASSWORD")
    if not name or not password:
        raise SystemExit("Set SHOWDOWN_USERNAME and SHOWDOWN_PASSWORD first.")
    if asyncio.run(asyncio.wait_for(check(name, password), 30)):
        print(f"{name} is flagged as a bot: it is approved.")
    else:
        print(f"{name} is not flagged as a bot yet.")


if __name__ == "__main__":
    main()
