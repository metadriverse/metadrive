import numpy as np

from metadrive.constants import TerminationState
from metadrive.engine.asset_loader import AssetLoader
from metadrive.envs import MetaDriveEnv
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.policy.replay_policy import ReplayEgoCarPolicy
from metadrive.utils import setup_logger


def test_reward_cost_done():
    rewards = dict(
        success_reward=1111,
        out_of_road_penalty=2222,
        crash_vehicle_penalty=3333,
        crash_object_penalty=4444,
        out_of_road_cost=5555,
        crash_vehicle_cost=6666,
        crash_object_cost=7777,
    )

    # Success
    # config = rewards.copy()
    # config["map"] = "S"
    # config["traffic_density"] = 0
    # try:
    #     env = MetaDriveEnv(config=config)
    #     env.reset()
    #     for _ in range(1000):
    #         o, r, tm, tc, i = env.step([0, 1])
    #         if tm or tc:
    #             break
    #     assert i[TerminationState.SUCCESS]
    #     assert i["cost"] == 0
    #     assert r == rewards["success_reward"]
    # finally:
    #     if "env" in locals():
    #         env.close()

    # Out of road
    # config = rewards.copy()
    # config["map"] = "S"
    # config["traffic_density"] = 0
    # try:
    #     env = MetaDriveEnv(config=config)
    #     env.reset()
    #     for _ in range(1000):
    #         o, r, tm, tc, i = env.step([1, 1])
    #         if tm or tc:
    #             break
    #     assert i[TerminationState.OUT_OF_ROAD]
    #     assert i["cost"] == rewards["out_of_road_cost"]
    #     assert r == -rewards["out_of_road_penalty"]
    # finally:
    #     if "env" in locals():
    #         env.close()

    # Crash vehicle
    config = rewards.copy()
    config["map"] = "SSS"
    config["traffic_density"] = 20
    try:
        env = MetaDriveEnv(config=config)
        env.reset()
        epr = 0
        for _ in range(1000):
            o, r, tm, tc, i = env.step([0, 1])
            epr += r
            # print("R: {}, Accu R: {}".format(r, epr))
            if tm or tc:
                epr = 0
                break
        assert i[TerminationState.CRASH]
        assert i[TerminationState.CRASH_VEHICLE]
        assert i["cost"] == rewards["crash_vehicle_cost"]
        assert r == -rewards["crash_vehicle_penalty"]
    finally:
        if "env" in locals():
            env.close()

    # # Crash object
    # config = rewards.copy()
    # config["map"] = "SSS"
    # config["traffic_density"] = 0
    # config['accident_prob'] = 1.0
    # # config["use_render"] = True
    # config.update({"_debug_crash_object": True})
    # try:
    #     env = MetaDriveEnv(config=config)
    #     env.reset()
    #     for _ in range(1000):
    #         o, r, tm, tc, i = env.step([0, 1])
    #         if tm or tc:
    #             break
    #     assert i[TerminationState.CRASH]
    #     assert i[TerminationState.CRASH_OBJECT]
    #     assert i["cost"] == rewards["crash_object_cost"]
    #     assert r == -rewards["crash_object_penalty"]
    # finally:
    #     if "env" in locals():
    #         env.close()


def test_scenario_env_heading_penalty_across_pi():
    """
    The heading term of the ScenarioEnv reward is a penalty: it is never positive. In this Waymo scenario the ego
    car drives where the heading angle jumps between +pi and -pi, so the raw difference between its heading and the
    heading of the reference trajectory is larger than pi on some steps although the two directions are close.
    """
    env = ScenarioEnv(
        dict(
            data_directory=AssetLoader.file_path("waymo", unix_style=False),
            num_scenarios=3,
            agent_policy=ReplayEgoCarPolicy,
        )
    )
    try:
        env.reset(seed=2)
        steps_across_pi = 0
        for _ in range(200):
            o, r, tm, tc, info = env.step([0, 0])
            raw_diff = abs(env.agent.heading_theta - env.agent.navigation.current_heading_theta_at_long)
            if raw_diff > np.pi:
                steps_across_pi += 1
                # The two directions differ by 2 * pi - raw_diff, which is the angle the penalty is based on.
                expected = -(2 * np.pi - raw_diff) / np.pi * env.config["heading_penalty"]
                assert np.isclose(info["step_reward_heading"], expected)
            assert info["step_reward_heading"] <= 0
            if tm or tc:
                break
        assert steps_across_pi > 0, "This scenario should contain steps whose raw heading difference is above pi"
    finally:
        env.close()


if __name__ == '__main__':
    setup_logger(True)
    test_reward_cost_done()
