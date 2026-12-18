import pytest

from metadrive.envs.marl_envs.tinyinter import MultiAgentTinyInter


@pytest.mark.parametrize("add_others_navi", [False, True])
def test_tiny_inter_communication_obs(add_others_navi):
    """With use_communication_obs=True the env can be built and stepped, and each observation fits its space."""
    num_agents = 4
    env = MultiAgentTinyInter(
        {
            "num_agents": num_agents,
            "num_RL_agents": num_agents,
            "use_communication_obs": True,
            "vehicle_config": {
                "lidar": {
                    "add_others_navi": add_others_navi
                }
            },
        }
    )
    try:
        env.reset()
        # One block per agent: slot index, relative position (2), relative velocity (2), and 2 checkpoints (2 + 2)
        # of that agent when add_others_navi is on.
        per_agent_dim = 9 if add_others_navi else 5
        lidar_state_dim = 19 + env.config["vehicle_config"]["lidar"]["num_lasers"]
        for _ in range(20):
            obs, rewards, terminated, truncated, info = env.step({agent_id: [0, 0.5] for agent_id in env.agents})
            for agent_id, agent_obs in obs.items():
                assert agent_obs.shape == (lidar_state_dim + num_agents * per_agent_dim, )
                assert env.observation_space[agent_id].contains(agent_obs)
    finally:
        env.close()


if __name__ == "__main__":
    test_tiny_inter_communication_obs(True)
