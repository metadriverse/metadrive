import numpy as np
import pytest

from metadrive import MetaDriveEnv, MultiAgentRoundaboutEnv
from metadrive.component.sensors.rgb_camera import RGBCamera


@pytest.mark.parametrize("norm_pixel", [True, False])
def test_reset_clears_the_image_stack(norm_pixel):
    env = MetaDriveEnv(
        dict(
            image_observation=True,
            norm_pixel=norm_pixel,
            sensors=dict(rgb_camera=(RGBCamera, 80, 60)),
            log_level=50,
        )
    )
    try:
        obs, _ = env.reset(seed=0)
        stack_size = obs["image"].shape[-1]
        assert [bool(obs["image"][..., i].any()) for i in range(stack_size)] == [False] * (stack_size - 1) + [True]
        for _ in range(stack_size):
            obs, *_ = env.step([0, 1])
        assert all(obs["image"][..., i].any() for i in range(stack_size))

        obs, _ = env.reset(seed=0)
        assert [bool(obs["image"][..., i].any()) for i in range(stack_size)] == [False] * (stack_size - 1) + [True]
        assert obs["image"].dtype == (np.float32 if norm_pixel else np.uint8)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_respawned_vehicle_gets_its_own_observation():
    env = MultiAgentRoundaboutEnv(
        dict(
            num_agents=2,
            image_observation=True,
            sensors=dict(rgb_camera=(RGBCamera, 80, 60)),
            norm_pixel=False,
            log_level=50,
        )
    )
    try:
        obs, _ = env.reset(seed=0)
        first_observations = {name: env.observations[name] for name in obs}
        new_agents = []
        # agent1 steers off the road, so it is removed and a new vehicle enters. agent0 stands still.
        for _ in range(400):
            actions = {name: ([1, 1] if name == "agent1" else [0, 0]) for name in env.agents}
            obs, *_ = env.step(actions)
            new_agents = [name for name in obs if name not in ("agent0", "agent1")]
            if new_agents and "agent0" in obs:
                break
        assert new_agents, "no vehicle respawned"
        new = new_agents[0]
        assert env.observations[new] is not env.observations["agent0"]
        assert all(env.observations[new] is not o for o in first_observations.values())
        # the stack of agent0 is not cleared when another vehicle respawns
        assert all(obs["agent0"]["image"][..., i].any() for i in range(obs["agent0"]["image"].shape[-1]))
        assert env.observation_space[new].contains(obs[new])
    finally:
        env.close()
