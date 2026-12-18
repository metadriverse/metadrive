from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


def test_safe_env(vis=False):
    config = {"num_scenarios": 100, "start_seed": 75}
    if vis:
        config["vehicle_config"] = {"show_line_to_navi_mark": True}
        config["use_render"] = True
        config["manual_control"] = True
        config["controller"] = "steering_wheel"

    env = SafeMetaDriveEnv(config)
    try:
        o, _ = env.reset()
        total_cost = 0
        for ep in range(5):
            for i in range(1, 100):
                o, r, tm, tc, info = env.step([0, 1])
                total_cost += info["cost"]
                assert env.observation_space.contains(o)
                if tm or tc:
                    total_cost = 0
                    # print("Reset")
                    env.reset()
        env.close()
    finally:
        env.close()


def test_safe_env_default_config_from_class():
    """default_config can be called on the class, as it can on MetaDriveEnv, and gives the SafeMetaDriveEnv values."""
    config = SafeMetaDriveEnv.default_config()
    assert config["accident_prob"] == 0.8
    assert config["crash_vehicle_done"] is False
    assert config["horizon"] == 1000


if __name__ == '__main__':
    test_safe_env(vis=True)
