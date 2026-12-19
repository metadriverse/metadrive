"""Test export_scenarios in a multi-agent environment where a respawned agent gets a new id."""
from collections import defaultdict

import pytest

from metadrive.envs.marl_envs import MultiAgentRoundaboutEnv

# force_seed_spawn_manager=True gives the same spawn places in every run. Without it the two vehicles are sometimes
# spawned side by side, agent1 then hits agent0, and the episode ends before a new agent enters.
CONFIG = dict(num_agents=2, log_level=50, force_seed_spawn_manager=True)


def _policies(policies):
    """Add the functions for the two agents that exist at the start of the episode to policies."""
    # agent1 steers off the road, so it is removed and a new agent enters. agent0 stands still.
    policies["agent0"] = lambda obs: [0, 0]
    policies["agent1"] = lambda obs: [1, 1]
    return policies


def test_export_scenarios_missing_policy_for_respawned_agent_explains_cause():
    """The KeyError for a respawned agent without a function names allow_respawn."""
    env = MultiAgentRoundaboutEnv(CONFIG)
    try:
        with pytest.raises(KeyError, match="allow_respawn"):
            env.export_scenarios(_policies({}), scenario_index=[0], max_episode_length=200)
    finally:
        env.close()


def test_export_scenarios_with_defaultdict_covers_respawned_agents():
    """A defaultdict is asked for the function of the respawned agent, and the export finishes."""
    env = MultiAgentRoundaboutEnv(CONFIG)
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
