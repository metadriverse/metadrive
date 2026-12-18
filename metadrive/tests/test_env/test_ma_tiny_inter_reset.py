from metadrive.envs.marl_envs.tinyinter import MultiAgentTinyInter


def test_tiny_inter_reset_return():
    """reset() returns (observations, infos), two dicts keyed by agent name, like the other multi-agent envs."""
    env = MultiAgentTinyInter({"num_agents": 4, "num_RL_agents": 4})
    try:
        ret = env.reset()
        assert isinstance(ret, tuple) and len(ret) == 2
        obs, info = ret
        assert set(obs.keys()) == set(info.keys()) == {"agent0", "agent1", "agent2", "agent3"}
        for agent_id, agent_obs in obs.items():
            assert env.observation_space[agent_id].contains(agent_obs)
            assert isinstance(info[agent_id], dict)
    finally:
        env.close()


if __name__ == "__main__":
    test_tiny_inter_reset_return()
