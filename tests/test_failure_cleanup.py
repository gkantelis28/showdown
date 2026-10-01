from unittest.mock import Mock
from stable_baselines3.common.vec_env import SubprocVecEnv
from showdown_vgc_agent.train import close_training_env


def test_failed_worker_cleanup_does_not_wait_for_battle_replies():
    env = Mock(spec=SubprocVecEnv)
    process, remote = Mock(), Mock()
    process.is_alive.return_value = True
    env.processes, env.remotes = [process], [remote]
    close_training_env(env, failed=True)
    process.terminate.assert_called_once()
    process.join.assert_called_once_with(timeout=5)
    remote.close.assert_called_once()
    env.close.assert_not_called()
    assert env.closed
