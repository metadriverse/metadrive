from metadrive.envs.marl_envs.tinyinter import MultiAgentTinyInter


def test_tiny_inter_truncated_has_all_key():
    """
    The truncated dict returned by step() has the key "__all__", like the terminated dict and like the other
    multi-agent envs. It is True exactly when every agent in the dict is truncated.
    """
    horizon = 10
    env = MultiAgentTinyInter({"num_agents": 4, "num_RL_agents": 4, "horizon": horizon, "allow_respawn": False})
    try:
        env.reset()
        for step in range(1, horizon + 1):
            obs, rewards, terminated, truncated, info = env.step({agent_id: [0, 0] for agent_id in env.agents})
            assert "__all__" in truncated
            agent_flags = [flag for agent_id, flag in truncated.items() if agent_id != "__all__"]
            assert truncated["__all__"] == all(agent_flags)
            assert set(truncated.keys()) == set(terminated.keys())
        assert truncated["__all__"], "All agents are truncated when the episode reaches the horizon"
    finally:
        env.close()


if __name__ == "__main__":
    test_tiny_inter_truncated_has_all_key()
