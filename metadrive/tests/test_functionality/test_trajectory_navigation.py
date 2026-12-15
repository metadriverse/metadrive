import numpy as np

from metadrive.component.navigation_module.trajectory_navigation import TrajectoryNavigation
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.utils.math import clip, wrap_to_pi


def test_trajectory_navigation_info():
    """
    Each checkpoint takes two values (heading and right hand side) and the last two values hold the lateral offset and
    heading error w.r.t. the reference trajectory. See #810.
    """
    env = ScenarioEnv({"num_scenarios": 3, "horizon": 50})
    ckpt_dim = TrajectoryNavigation.NUM_WAY_POINT * TrajectoryNavigation.CHECK_POINT_INFO_DIM
    try:
        for seed in range(3):
            env.reset(seed=seed)
            pairs_differ = False
            for _ in range(20):
                env.step([0.0, 0.0])
                navigation = env.agent.navigation
                navi_info = navigation.get_navi_info()
                assert navi_info.shape == (TrajectoryNavigation.get_navigation_info_dim(), )
                assert navi_info.shape == (ckpt_dim + 2, )

                ckpts = navi_info[:ckpt_dim].reshape(-1, TrajectoryNavigation.CHECK_POINT_INFO_DIM)
                pairs_differ = pairs_differ or not np.array_equal(ckpts[:, 0], ckpts[:, 1])

                # the lateral offset and heading error are the last two dims
                max_lateral_dist = env.engine.global_config["max_lateral_dist"]
                lateral = clip((navigation.current_lateral / max_lateral_dist + 1) / 2, 0.0, 1.0)
                heading_error = wrap_to_pi(navigation.current_heading_theta_at_long - env.agent.heading_theta)
                heading_error = clip((heading_error / np.pi + 1) / 2, 0.0, 1.0)
                assert np.isclose(navi_info[-2], lateral, atol=1e-5)
                assert np.isclose(navi_info[-1], heading_error, atol=1e-5)
            # a checkpoint's heading and right hand side coordinates are not the same value written twice
            assert pairs_differ, "Heading and right hand side coordinates of all checkpoints were always equal"
    finally:
        env.close()
