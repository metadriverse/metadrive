"""Tests for the record, replay and scenario export fixes."""
import copy

import numpy as np
import pytest

from metadrive.envs.marl_envs import MultiAgentRoundaboutEnv
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy

CONFIG = dict(num_scenarios=3, start_seed=0, traffic_density=0.1, agent_policy=IDMPolicy, horizon=40, log_level=50)


def _record(env, seed=0):
    """Record one episode driven by the IDM policy. Return the recording and the ego positions."""
    env.config["record_episode"] = True
    env.config["replay_episode"] = None
    env.reset(seed=seed)
    positions = []
    while True:
        positions.append(np.array(env.agent.position))
        _, _, tm, tc, _ = env.step([0, 1])
        if tm or tc:
            break
    episode = env.engine.dump_episode()
    env.config["record_episode"] = False
    return episode, positions


def _replay(env, episode, seed=0):
    """Replay a recording until the replay is done. Return the ego positions."""
    env.config["replay_episode"] = episode
    env.config["record_episode"] = False
    env.reset(seed=seed)
    positions = []
    while True:
        positions.append(np.array(env.agent.position))
        _, _, _, _, info = env.step([0, 1])
        if info.get("replay_done", False):
            break
    return positions


def test_replay_keeps_recording_and_can_repeat():
    """A replay must not empty the recording, so the same recording can be replayed again."""
    env = MetaDriveEnv(CONFIG)
    try:
        episode, recorded = _record(env)
        num_frames = len(episode["frame"])
        first = _replay(env, episode)
        assert len(episode["frame"]) == num_frames
        second = _replay(env, episode)
        assert len(first) == len(second) == len(recorded)
        np.testing.assert_allclose(first, recorded, atol=1e-2)
        np.testing.assert_allclose(second, recorded, atol=1e-2)
    finally:
        env.close()


def test_step_after_replay_done():
    """Stepping after the replay is done must not fail, and the objects stay at the last frame."""
    env = MetaDriveEnv(CONFIG)
    try:
        episode, _ = _record(env)
        _replay(env, episode)
        last = np.array(env.agent.position)
        for _ in range(3):
            _, _, _, _, info = env.step([0, 1])
            assert info["replay_done"]
            np.testing.assert_allclose(np.array(env.agent.position), last, atol=1e-3)
    finally:
        env.close()


def test_reset_after_replay_under_another_seed():
    """A replay under a seed with a different map must leave the environment able to reset."""
    env = MetaDriveEnv(CONFIG)
    try:
        episode, recorded = _record(env, seed=0)
        # The map of seed 1 is different, so the replay has to build the recorded map itself.
        replayed = _replay(env, episode, seed=1)
        np.testing.assert_allclose(replayed, recorded, atol=1e-2)
        replayed = _replay(env, episode, seed=1)
        np.testing.assert_allclose(replayed, recorded, atol=1e-2)
        env.config["replay_episode"] = None
        env.reset(seed=2)
        env.step([0, 1])
    finally:
        env.close()


@pytest.mark.parametrize("full_replay_first", [True, False])
def test_switch_replay_mode(full_replay_first):
    """One environment can switch between a full replay and only_reset_when_replay."""
    env = MetaDriveEnv(CONFIG)
    try:
        episode, recorded = _record(env)

        def full():
            """Replay the whole recording."""
            env.config["only_reset_when_replay"] = False
            np.testing.assert_allclose(_replay(env, episode), recorded, atol=1e-2)

        def only_reset():
            """Restore the first frame, then drive freely."""
            env.config["only_reset_when_replay"] = True
            env.config["replay_episode"] = copy.deepcopy(episode)
            env.reset(seed=0)
            np.testing.assert_allclose(np.array(env.agent.position), recorded[0], atol=1e-2)
            for _ in range(5):
                env.step([0, 1])

        for run in [full, only_reset, full] if full_replay_first else [only_reset, full, only_reset]:
            run()
        env.config["only_reset_when_replay"] = False
        env.config["replay_episode"] = None
        env.reset(seed=0)
        env.step([0, 1])
    finally:
        env.close()


def test_replay_episode_in_constructor():
    """The recording can be passed as replay_episode in the config of the constructor."""
    env = MetaDriveEnv(CONFIG)
    try:
        episode, recorded = _record(env)
    finally:
        env.close()
    user_config = dict(CONFIG, replay_episode=episode)
    env = MetaDriveEnv(user_config)
    try:
        assert user_config["replay_episode"] is episode
        np.testing.assert_allclose(_replay(env, episode), recorded, atol=1e-2)
    finally:
        env.close()


def test_replay_scenario_env_recording_gives_clear_error():
    """A recording from ScenarioEnv can not be replayed, and the error says what to do instead."""
    from metadrive.engine.asset_loader import AssetLoader
    from metadrive.envs.scenario_env import ScenarioEnv
    from metadrive.policy.replay_policy import ReplayEgoCarPolicy
    env = ScenarioEnv(
        dict(
            agent_policy=ReplayEgoCarPolicy,
            data_directory=AssetLoader.file_path("nuscenes", unix_style=False),
            num_scenarios=1,
            horizon=20,
            log_level=50
        )
    )
    try:
        episode, _ = _record(env)
        env.config["replay_episode"] = episode
        with pytest.raises(NotImplementedError, match="export_scenarios"):
            env.reset(seed=0)
    finally:
        env.close()


def test_export_scenarios_policy_input():
    """export_scenarios gives the policy an observation in every step."""
    for record_before in [True, False]:
        env = MetaDriveEnv(
            dict(num_scenarios=3, traffic_density=0.1, horizon=40, log_level=50, record_episode=record_before)
        )
        try:
            env.reset()
            inputs = []

            def policy(obs):
                """Store what the policy receives."""
                inputs.append(obs)
                return [0, 1]

            scenarios, _ = env.export_scenarios(policy, [0, 1], max_episode_length=5)
            assert set(scenarios.keys()) == {0, 1}
            assert all(isinstance(obs, np.ndarray) for obs in inputs)
            assert env.config["record_episode"] is False
        finally:
            env.close()


def test_export_scenarios_multi_agent():
    """export_scenarios works with a dict of policies in a multi-agent environment."""
    env = MultiAgentRoundaboutEnv(dict(num_agents=2, horizon=20, allow_respawn=False, log_level=50))
    try:
        env.reset()
        policies = {agent_id: (lambda obs: [0, 1]) for agent_id in env.agents.keys()}
        scenarios, done_info = env.export_scenarios(policies, [0])
        scenario = scenarios[0]
        assert scenario["metadata"]["sdc_id"] in scenario["tracks"]
        assert len(scenario["metadata"]["agent_to_object"]) == 2
    finally:
        env.close()


def test_unknown_destination_only_warns():
    """set_route with an unknown destination keeps the old result and does not raise."""
    env = MetaDriveEnv(dict(map="SCS", traffic_density=0, num_scenarios=1, log_level=50))
    try:
        env.reset()
        navigation = env.agent.navigation
        checkpoints = list(navigation.checkpoints)
        navigation.set_route(env.agent.lane_index, "no_such_node")
        assert navigation.checkpoints == list(env.agent.lane_index[:2])
        navigation.set_route(env.agent.lane_index, checkpoints[-1])
        assert navigation.checkpoints == checkpoints
    finally:
        env.close()


def test_set_state_preserves_roll_and_pitch():
    """set_state(get_state()) must preserve roll and pitch for vehicles and other BaseObject instances."""
    from metadrive.component.static_object.traffic_object import TrafficCone

    env = MetaDriveEnv(dict(map="S", traffic_density=0, num_scenarios=1, log_level=50))
    try:
        env.reset(seed=0)
        vehicle = env.agent
        vehicle.set_roll(10)
        vehicle.set_pitch(5)
        state = vehicle.get_state()
        vehicle.set_state(state)
        np.testing.assert_allclose([vehicle.roll, vehicle.pitch], [state["roll"], state["pitch"]], atol=1e-6)

        cone = env.engine.spawn_object(TrafficCone, position=[5, 0], heading_theta=0, random_seed=0)
        cone.set_roll(-8)
        cone.set_pitch(4)
        cone_state = cone.get_state()
        cone.set_state(cone_state)
        np.testing.assert_allclose([cone.roll, cone.pitch], [cone_state["roll"], cone_state["pitch"]], atol=1e-6)
    finally:
        env.close()


def test_replay_preserves_roll_and_pitch():
    """Replaying a recorded episode must restore the recorded roll and pitch."""
    config = dict(map="SXS", traffic_density=0, log_level=50)
    env = MetaDriveEnv(dict(config, record_episode=True))
    try:
        env.reset(seed=0)
        recorded = []
        for step in range(100):
            action = [0.0, -1.0] if step >= 80 else [0.3 if step % 40 < 20 else -0.3, 1.0]
            env.step(action)
            recorded.append((float(env.agent.roll), float(env.agent.pitch)))
        recording = env.engine.dump_episode()
    finally:
        env.close()

    assert max(abs(r) for r, _ in recorded) > 0.01
    assert max(abs(p) for _, p in recorded) > 0.01

    replay_env = MetaDriveEnv(dict(config, replay_episode=recording))
    try:
        replay_env.reset(seed=0)
        for recorded_roll, recorded_pitch in recorded:
            replay_env.step([0, 0])
            agent = list(replay_env.engine.replay_manager.replay_agents.values())[0]
            np.testing.assert_allclose([agent.roll, agent.pitch], [recorded_roll, recorded_pitch], atol=1e-5)
    finally:
        replay_env.close()
