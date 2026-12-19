import pytest

from metadrive.envs.metadrive_env import MetaDriveEnv


def _record_episode():
    env = MetaDriveEnv(dict(map="SXS", traffic_density=0, record_episode=True, log_level=50))
    try:
        env.reset(seed=0)
        for _ in range(20):
            env.step([0, 1])
        return env.engine.dump_episode()
    finally:
        env.close()


def test_replay_on_kept_map_of_other_settings_raises_clear_error():
    recording = _record_episode()
    env = MetaDriveEnv(dict(map="CCC", traffic_density=0, log_level=50))
    try:
        env.reset(seed=0)
        env.config["replay_episode"] = recording
        with pytest.raises(ValueError, match="not the map of the recording"):
            env.reset(seed=0)
    finally:
        env.close()


def test_replay_on_kept_map_of_same_settings_still_works():
    recording = _record_episode()
    env = MetaDriveEnv(dict(map="SXS", traffic_density=0, log_level=50))
    try:
        env.reset(seed=0)
        env.config["replay_episode"] = recording
        env.reset(seed=0)
        for _ in range(5):
            env.step([0, 0])
    finally:
        env.close()


if __name__ == "__main__":
    test_replay_on_kept_map_of_other_settings_raises_clear_error()
    test_replay_on_kept_map_of_same_settings_still_works()
