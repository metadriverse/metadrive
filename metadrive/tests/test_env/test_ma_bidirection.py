import numpy as np

from metadrive.envs.marl_envs.marl_bidirection import MultiAgentBidirectionEnv
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from metadrive.envs.marl_envs.multi_agent_metadrive import MULTI_AGENT_METADRIVE_DEFAULT_CONFIG
MULTI_AGENT_METADRIVE_DEFAULT_CONFIG["force_seed_spawn_manager"] = True


def test_ma_bidirection_idm(render=False):
    env = MetaDriveEnv(
        {
            "num_scenarios": 1,
            "traffic_density": 0,
            "start_seed": 22,
            "manual_control": False,
            "use_render": render,
            "map": "yBY",
            "agent_policy": IDMPolicy,
        }
    )
    index = ('1y0_1_', '2B0_0_', 0)
    try:
        o, _ = env.reset()
        env.agent.set_velocity([1, 0.1], 10)
        # print(env.agent.speed)
        pass_test = False
        for s in range(1, 10000):
            o, r, tm, tc, info = env.step(env.action_space.sample())
            _, lat = env.agent.lane.local_coordinates(env.agent.position)
            if abs(lat) > env.agent.lane.width / 2 + 0.1 and len(env.agent.navigation.current_ref_lanes) == 1:
                raise ValueError("IDM can not pass bidirection block")
            if env.agent.lane.index == index and abs(lat) < 0.1:
                pass_test = True
            if (tm or tc) and info["arrive_dest"]:
                break
        assert pass_test
        env.close()
    finally:
        env.close()


def test_ma_bidirection_env_step():
    """MultiAgentBidirectionEnv can be reset and stepped, and returns one finite reward per agent."""
    env = MultiAgentBidirectionEnv({"num_agents": 4})
    try:
        obs, _ = env.reset()
        for _ in range(10):
            obs, rewards, terminated, truncated, info = env.step({agent_id: [0, 1] for agent_id in obs})
            assert set(rewards.keys()) == set(obs.keys())
            assert all(np.isfinite(reward) for reward in rewards.values())
    finally:
        env.close()


def test_ma_bidirection_subclass_use_lateral_key():
    """A subclass that defines the config key "use_lateral" still has the lateral factor decided by that key."""
    def make_env_class(use_lateral):
        class BidirectionWithOwnKey(MultiAgentBidirectionEnv):
            @staticmethod
            def default_config():
                config = MultiAgentBidirectionEnv.default_config()
                config.update(dict(use_lateral=use_lateral), allow_add_new_key=True)
                return config

        return BidirectionWithOwnKey

    def rollout(use_lateral):
        env = make_env_class(use_lateral)({"num_agents": 4, "allow_respawn": False, "force_seed_spawn_manager": True})
        total = 0.0
        try:
            obs, _ = env.reset(seed=0)
            for step in range(30):
                actions = {agent_id: [0.3 if step % 2 == 0 else -0.3, 1] for agent_id in obs}
                obs, rewards, terminated, truncated, info = env.step(actions)
                total += sum(rewards.values())
                if terminated["__all__"] or truncated["__all__"]:
                    break
        finally:
            env.close()
        return total

    assert rollout(use_lateral=True) < rollout(use_lateral=False)


if __name__ == "__main__":
    test_ma_bidirection_idm(True)
