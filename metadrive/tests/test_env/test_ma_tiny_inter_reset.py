import pytest

from metadrive.envs.marl_envs.tinyinter import MultiAgentTinyInter


@pytest.mark.parametrize("num_RL_agents", [4, 2])
def test_tiny_inter_reset_return(num_RL_agents):
    """
    reset() returns (observations, infos), two dicts keyed by agent name, like the other multi-agent envs.
    With num_RL_agents below num_agents, both dicts hold only the agents that the caller controls.
    """
    env = MultiAgentTinyInter({"num_agents": 4, "num_RL_agents": num_RL_agents})
    try:
        ret = env.reset()
        assert isinstance(ret, tuple) and len(ret) == 2
        obs, info = ret
        assert isinstance(obs, dict) and isinstance(info, dict)
        assert len(obs) == num_RL_agents
        assert set(obs.keys()) == set(info.keys())
        for agent_id, agent_obs in obs.items():
            assert env.observation_space[agent_id].contains(agent_obs)
            assert isinstance(info[agent_id], dict)
    finally:
        env.close()


if __name__ == "__main__":
    test_tiny_inter_reset_return(4)
