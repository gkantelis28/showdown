from showdown_vgc_agent.supervise import recovery_allowed
import json
import socket
import pytest
from showdown_vgc_agent.supervise import run


def test_server_crash_recovers_but_training_errors_and_success_do_not():
    assert recovery_allowed(1, 1, 0, 3)
    assert recovery_allowed(0, 1, 2, 3)  # unexpected server shutdown
    assert not recovery_allowed(None, 1, 0, 3)  # server healthy: investigate trainer
    assert not recovery_allowed(1, 0, 0, 3)  # finished campaign
    assert not recovery_allowed(1, 1, 3, 3)  # retry budget exhausted


def test_occupied_port_is_left_alone_and_failure_is_recorded(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        protocol = dict(server_ports=str(listener.getsockname()[1]),
                        warmup_steps=10, round_steps=10, battles=1, n_envs=1, seed=0)
        (tmp_path / "protocol.json").write_text(json.dumps(protocol))
        with pytest.raises(RuntimeError, match="already in use"):
            run(tmp_path, tmp_path)
        assert listener.fileno() != -1
        status = json.loads((tmp_path / "supervisor/status.json").read_text())
        assert status["state"] == "failed"
        assert "already in use" in status["error"]
