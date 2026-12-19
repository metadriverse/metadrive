from collections import defaultdict

import pytest

from metadrive.envs.marl_envs import MultiAgentRoundaboutEnv


def _policies(policies):
    # agent1 steers off the road, so it is removed and a new agent enters. agent0 stands still.
    policies["agent0"] = lambda obs: [0, 0]
    policies["agent1"] = lambda obs: [1, 1]
    return policies


def test_export_scenarios_missing_policy_for_respawned_agent_explains_cause():
    env = MultiAgentRoundaboutEnv(dict(num_agents=2, log_level=50))
    try:
        with pytest.raises(KeyError, match="allow_respawn"):
            env.export_scenarios(_policies({}), scenario_index=[0], max_episode_length=200)
    finally:
        env.close()


def test_export_scenarios_with_defaultdict_covers_respawned_agents():
    env = MultiAgentRoundaboutEnv(dict(num_agents=2, log_level=50))
    try:
        policies = _policies(defaultdict(lambda: (lambda obs: [0, 0])))
        scenarios, _ = env.export_scenarios(policies, scenario_index=[0], max_episode_length=200)
        assert len(scenarios) == 1
        assert len(policies) > 2
    finally:
        env.close()


if __name__ == "__main__":
    test_export_scenarios_missing_policy_for_respawned_agent_explains_cause()
    test_export_scenarios_with_defaultdict_covers_respawned_agents()
