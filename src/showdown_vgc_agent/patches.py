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
            # Tracking gap on a mon or its moves. Dropping this one
            # message keeps the battle - and the run - alive.
            _LOGGER.warning(
                "Skipped unparseable battle message %s in %s: KeyError(%s)",
                split_message[:4],
                getattr(self, "battle_tag", "?"),
                error,
            )

    AbstractBattle.parse_message = parse_message
