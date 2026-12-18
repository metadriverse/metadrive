import numpy as np
from metadrive.envs.scenario_env import ScenarioEnv, AssetLoader
from metadrive.envs.top_down_env import TopDownSingleFrameMetaDriveEnv, TopDownMetaDrive, TopDownMetaDriveEnvV2


def test_top_down_rendering():
    for env in [
            TopDownSingleFrameMetaDriveEnv(dict(num_scenarios=5, map="C", traffic_density=1.0)),
            TopDownMetaDrive(dict(num_scenarios=5, map="C", traffic_density=1.0)),
            TopDownMetaDrive(dict(num_scenarios=5, map="C", frame_stack=1, post_stack=2)),
            TopDownMetaDriveEnvV2(dict(num_scenarios=5, map="C", frame_stack=1, post_stack=2)),
            ScenarioEnv(dict(
                num_scenarios=1,
                start_scenario_index=0,
                data_directory=AssetLoader.file_path("waymo", unix_style=False),
            )),
            ScenarioEnv(dict(
                num_scenarios=1,
                start_scenario_index=1,
                data_directory=AssetLoader.file_path("waymo", unix_style=False),
            )),
            ScenarioEnv(dict(
                num_scenarios=1,
                start_scenario_index=2,
                data_directory=AssetLoader.file_path("waymo", unix_style=False),
            )),
    ]:
        try:
            for _ in range(5):
                o, _ = env.reset()
                assert np.mean(o) > 0.0
                for _ in range(10):
                    o, *_ = env.step([0, 1])
                    assert np.mean(o) > 0.0
                for _ in range(10):
                    o, *_ = env.step([-0.05, 1])
                    assert np.mean(o) > 0.0
        finally:
            env.close()


def test_top_down_past_pos_side():
    """A past position on the left of the ego car is drawn left of the image center, one behind it below."""
    import pygame
    from metadrive.constants import DEFAULT_AGENT

    env = TopDownMetaDrive(dict(num_scenarios=1, map="S", traffic_density=0.0))
    try:
        env.reset()
        obs = env.observations[DEFAULT_AGENT]
        position = np.asarray(env.agent.position)
        heading = env.agent.heading_theta
        forward_dir = np.array([np.cos(heading), np.sin(heading)])
        left_dir = np.array([-np.sin(heading), np.cos(heading)])

        # A past position 5 m behind and 3 m to the left of the car, followed by fillers so that it gets drawn.
        obs.stack_past_pos.clear()
        obs.stack_past_pos.append(position - 5 * forward_dir + 3 * left_dir)
        for _ in range(obs.frame_skip - 1):
            obs.stack_past_pos.append(position)
        obs.render()

        center = obs.resolution[0] / 2
        xs, ys = np.nonzero(pygame.surfarray.array3d(obs.canvas_past_pos)[..., 0])
        expected_x = center - 3 * obs.scaling
        expected_y = center + 5 * obs.scaling
        assert np.any((np.abs(xs - expected_x) <= 1.5) & (np.abs(ys - expected_y) <= 1.5)), (xs, ys)
    finally:
        env.close()


def _vis_top_down_with_panda_render():
    env = TopDownMetaDrive(dict(use_render=True))
    try:
        o, _ = env.reset()
        for i in range(1000):
            o, r, tm, tc, i = env.step([0, 1])
            if tm or tc:
                break
    finally:
        env.close()


def _vis_top_down_with_panda_render_and_top_down_visualization():
    env = TopDownMetaDrive({"use_render": True})
    try:
        o, _ = env.reset()
        for i in range(2000):
            o, r, tm, tc, i = env.step([0, 1])
            if tm or tc:
                break
            env.render(mode="top_down")
    finally:
        env.close()


if __name__ == "__main__":
    # test_top_down_rendering()
    # _vis_top_down_with_panda_render()
    _vis_top_down_with_panda_render_and_top_down_visualization()
