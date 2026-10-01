import asyncio
import threading
import pytest
from poke_env.environment.env import _AsyncQueue
from showdown_vgc_agent.patches import apply_poke_env_patches


def test_missing_battle_update_times_out_and_queue_still_works(monkeypatch):
    apply_poke_env_patches()
    monkeypatch.setenv("SVA_TURN_TIMEOUT", "0.02")
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    try:
        queue = _AsyncQueue(loop)
        with pytest.raises(TimeoutError, match="No battle update"):
            queue.race_get()
        queue.put("next battle")
        assert queue.race_get() == "next battle"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()
