import numpy as np

from metadrive.envs.metadrive_env import MetaDriveEnv


def test_coordinates_shift():
    try:
        env = MetaDriveEnv(
            {
                "num_scenarios": 100,
                "traffic_density": .0,
                "traffic_mode": "trigger",
                "start_seed": 22,
                # "manual_control": True,
                # "use_render": True,
                "decision_repeat": 5,
                "norm_pixel": True,
                "pstats": True,
                # "discrete_action": True,
                "map": "SSSSSS",
            }
        )
        env.reset()
        env.agent.set_velocity([1, 0], 10)
        # print(env.agent.speed)
        pos = [(x, y) for x in [-10, 0, 10] for y in [-20, 0, 20]] * 10
        p = pos.pop()
        for s in range(1, 100000):
            o, r, tm, tc, info = env.step([1, 0.3])
            if s % 10 == 0:
                if len(pos) == 0:
                    break
                p = pos.pop()
            p = np.asarray(p)
            heading, side = env.agent.convert_to_local_coordinates(p, env.agent.position)
            recover_pos = env.agent.convert_to_world_coordinates([heading, side], env.agent.position)
            if abs(recover_pos[0] - p[0]) + abs(recover_pos[1] - p[1]) > 0.1:
                raise ValueError("vehicle coordinates convert error!")
            if tm:
                break
    finally:
        env.close()


def test_convert_to_world_coordinates_with_3d_vector():
    """
    BaseVehicle.convert_to_world_coordinates accepts a vector of 3 elements (forward, left, up) and ignores the third
    one. The result is the same as for the 2-element vector (forward, left).
    """
    env = MetaDriveEnv({"num_scenarios": 1, "traffic_density": 0., "map": "S", "use_render": False, "log_level": 50})
    try:
        env.reset()
        vehicle = env.agent
        vehicle.set_heading_theta(np.deg2rad(30))
        for forward, left in [(10, 2), (-3, 0), (0, 4), (5, -6)]:
            expected = vehicle.convert_to_world_coordinates([forward, left], vehicle.position)
            for up in [0, 5, -1]:
                result = vehicle.convert_to_world_coordinates([forward, left, up], vehicle.position)
                np.testing.assert_allclose(result, expected, atol=1e-5)
    finally:
        env.close()


if __name__ == "__main__":
    test_coordinates_shift()
