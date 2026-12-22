"""Runtime patches for poke-env robustness during long runs.

A 2.5M-step experiment is seven and a half hours and roughly 250,000
battles. At that scale a one-in-a-million message parse failure is not
hypothetical: the seed-variance run died at 2.02M steps on

    KeyError: 'round'
    abstract_battle.py:728  overridden = mon.moves[Move.retrieve_id(...)]

when a move override named a move poke-env had not recorded on that mon.
The exception is raised inside the websocket handler task, so `strict=False`
(which only covers order/action conversion) does not catch it, the
connection dies, and the training process hangs rather than raising -
meaning even the save-on-exit handler never runs. Only the periodic
checkpoints survived.

`parse_message` is therefore wrapped to swallow KeyError specifically.
That error means poke-env's tracking of a mon or its moves has a gap, and
skipping the message costs a little bookkeeping accuracy on one battle -
against losing the entire run. Every other exception type still
propagates, so genuine bugs are not hidden.
"""

from __future__ import annotations

import logging
import asyncio
import os

from poke_env.battle.abstract_battle import AbstractBattle

_LOGGER = logging.getLogger(__name__)
_APPLIED = False


def apply_poke_env_patches() -> None:
    """Idempotent; safe to call from every spawned worker."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    original = AbstractBattle.parse_message

    def parse_message(self, split_message):
        try:
            return original(self, split_message)
        except KeyError as error:
            if not (len(split_message) > 2 and split_message[1] == "move"
                    and any(str(part).startswith("[from] move:") for part in split_message)):
                raise
            # Tracking gap on a mon or its moves. Dropping this one
            # message keeps the battle - and the run - alive.
            _LOGGER.warning(
                "Skipped unparseable battle message %s in %s: KeyError(%s)",
                split_message[:4],
                getattr(self, "battle_tag", "?"),
                error,
            )

    AbstractBattle.parse_message = parse_message

    from showdown_vgc_agent.config import DEX_PATH
    if DEX_PATH is not None:
        import json
        from poke_env.battle import Pokemon
        from poke_env.data import to_id_str
        data = json.loads(DEX_PATH.read_text(encoding="utf-8"))
        stones = data["mega_stones"]
        original_mega = Pokemon.mega_evolve

        def mega_evolve(self, stone):
            species = stones.get(to_id_str(stone))
            if isinstance(species, dict):
                species = next((form for base, form in species.items()
                    if to_id_str(base) == self.base_species), None)
            if species:
                self.temporary_ability = None
                self._update_from_pokedex(species, store_species=False)
            else:
                original_mega(self, stone)

        Pokemon.mega_evolve = mega_evolve

        # Champions computes contextual targets in the simulator (e.g. Curse
        # is self-targeting for Mudsdale). poke-env 0.15 reads the move IDs
        # from requests but drops their target fields, leaving stale dex
        # targets in both the policy mask and scripted opponents.
        original_available_moves = Pokemon.available_moves_from_request

        def available_moves_from_request(self, request):
            moves = original_available_moves(self, request)
            # A locked-in move (Outrage, recharge, a charging turn) arrives
            # with no target, and the server then demands one as for a
            # "normal" move, whatever the dex says. It substitutes the
            # locked target itself, so any legal choice will do.
            targets = {entry["id"]: entry.get("target", "normal")
                       for entry in request["moves"]}
            for move in moves:
                if move.id in targets:
                    move.request_target = targets[move.id]
            return moves

        Pokemon.available_moves_from_request = available_moves_from_request

    # poke-env waits forever for turn updates after a websocket parser
    # task crashes. Bound that wait so the learner can save and surface
    # a failure rather than silently consuming hours without any updates.
    from poke_env.environment.env import _AsyncQueue

    def race_get(self, *events):
        timeout = float(os.environ.get("SVA_TURN_TIMEOUT", "120"))

        async def race():
            get_task = asyncio.create_task(self.async_get())
            tasks = [get_task, *[asyncio.create_task(e.wait()) for e in events]]
            try:
                done, _ = await asyncio.wait(tasks, timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    raise TimeoutError(f"No battle update for {timeout}s; inspect simulator/parser logs")
                return get_task.result() if get_task in done else None
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        future = asyncio.run_coroutine_threadsafe(race(), self._loop)
        try:
            return future.result(timeout=timeout + 5)
        except TimeoutError:
            future.cancel()
            raise

    _AsyncQueue.race_get = race_get
