import numpy as np
import pygame
import pytest

from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.constants import TARGET_VEHICLES, TRAFFIC_VEHICLES
from metadrive.engine.top_down_renderer import TopDownRenderer
from metadrive.envs.marl_envs import MultiAgentRoundaboutEnv
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.manager.traffic_manager import TrafficMode


def _make_env(traffic_mode=TrafficMode.Trigger):
    return MetaDriveEnv(dict(map="SS", traffic_density=0.2, traffic_mode=traffic_mode, log_level=50))


def test_manager_get_objects_keyword_filter():
    """
    The filter can be passed to manager.get_objects() by keyword.
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        manager = env.engine.traffic_manager
        by_keyword = manager.get_objects(filter=lambda obj: isinstance(obj, BaseVehicle))
        by_position = manager.get_objects(lambda obj: isinstance(obj, BaseVehicle))
        assert len(by_keyword) > 0
        assert set(by_keyword.keys()) == set(by_position.keys())
    finally:
        env.close()


def test_manager_clear_objects_function_filter():
    """
    A filter function given to manager.clear_objects() clears the objects of this manager only.
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        manager = env.engine.traffic_manager
        traffic_ids = set(manager.spawned_objects.keys())
        assert len(traffic_ids) > 0
        ego_id = env.agent.id
        assert ego_id not in traffic_ids

        # The ego vehicle is a BaseVehicle too, but it is spawned by the agent manager.
        cleared = manager.clear_objects(lambda obj: isinstance(obj, BaseVehicle))
        assert set(cleared) == traffic_ids
        assert len(manager.spawned_objects) == 0
        assert ego_id in env.engine.get_objects()
        assert traffic_ids.isdisjoint(env.engine.get_objects().keys())

        env.step([0, 0])
        env.reset(seed=0)
        assert len(env.engine.traffic_manager.spawned_objects) == len(traffic_ids)

        # An object that was removed through the engine is skipped, although the manager still lists it.
        manager = env.engine.traffic_manager
        traffic_ids = list(manager.spawned_objects.keys())
        env.engine.clear_objects(traffic_ids[:1])
        cleared = manager.clear_objects(lambda obj: isinstance(obj, BaseVehicle))
        assert set(cleared) == set(traffic_ids[1:])
        # Tell the manager about the object removed through the engine, so that the environment can close.
        manager.spawned_objects.pop(traffic_ids[0])
    finally:
        env.close()


@pytest.mark.parametrize("traffic_mode", [TrafficMode.Trigger, TrafficMode.Respawn])
def test_traffic_manager_global_states(traffic_mode):
    """
    get_global_states() and get_global_init_states() return one state for each traffic vehicle.
    """
    env = _make_env(traffic_mode)
    try:
        env.reset(seed=0)
        manager = env.engine.traffic_manager
        traffic_ids = set(manager.spawned_objects.keys())
        assert len(traffic_ids) > 0

        states = manager.get_global_states()
        assert set(states[TRAFFIC_VEHICLES].keys()) == traffic_ids
        assert set(states[TARGET_VEHICLES].keys()) == {env.agent.id}

        init_states = manager.get_global_init_states()
        assert set(init_states.keys()) == traffic_ids
        for name, state in init_states.items():
            assert state["index"] == name
            assert state["type"] == manager.spawned_objects[name].class_name
    finally:
        env.close()


def test_get_agent_with_unknown_name():
    """
    Asking the agent manager for an agent that does not exist raises ValueError, or returns None on request.
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        with pytest.raises(ValueError):
            env.engine.agent_manager.get_agent("no_such_agent")
        assert env.engine.agent_manager.get_agent("no_such_agent", raise_error=False) is None
    finally:
        env.close()


@pytest.mark.parametrize("target_agent_heading_up", [False, True])
def test_top_down_show_agent_name(target_agent_heading_up):
    """
    The top-down renderer draws the agent name when show_agent_name is True.
    """
    frames = []
    for show_agent_name in [False, True]:
        env = _make_env()
        try:
            env.reset(seed=0)
            frame = env.render(
                mode="topdown",
                window=False,
                show_agent_name=show_agent_name,
                target_agent_heading_up=target_agent_heading_up
            )
            frames.append(frame)
        finally:
            env.close()
    assert frames[0].shape == frames[1].shape
    assert (frames[0] != frames[1]).any()


@pytest.mark.parametrize("target_agent_heading_up", [False, True])
def test_top_down_agent_name_position(target_agent_heading_up, monkeypatch):
    """
    With several agents, each name is drawn on its own agent, and nothing is drawn anywhere else.
    """
    # Without a 3D window a multi-agent environment tracks no agent, so the test chooses one.
    tracked = []
    monkeypatch.setattr(TopDownRenderer, "current_track_agent", property(lambda self: tracked[0]))
    env = MultiAgentRoundaboutEnv(dict(num_agents=6, log_level=50))
    try:
        env.reset(seed=0)
        # Track an agent that does not face along the world y axis. Then the heading-up view is rotated by an angle
        # whose sine is not zero, and a rotation in the wrong direction puts the names in the wrong place.
        tracked.append(max(env.agents.values(), key=lambda agent: abs(np.cos(agent.heading_theta))))
        assert abs(np.cos(tracked[0].heading_theta)) > 0.5
        kwargs = dict(
            mode="topdown",
            window=False,
            semantic_map=True,
            num_stack=1,
            scaling=2,
            target_agent_heading_up=target_agent_heading_up
        )
        # Render the same simulation state twice: without the names, then with the names.
        without_names = np.array(env.render(**kwargs))
        renderer = env.top_down_renderer
        pygame.font.init()
        renderer.show_agent_name = True
        with_names = np.array(env.render(**kwargs))
        rows, columns = np.nonzero((without_names != with_names).any(axis=-1))
        assert len(rows) > 0

        # Where each agent should be on the screen. The tracked agent is at the center of the screen.
        height, width = without_names.shape[:2]
        track = renderer.current_track_agent
        heading = track.heading_theta
        expected = []
        for agent in env.agents.values():
            x, y = np.array(agent.position) - np.array(track.position)
            if target_agent_heading_up:
                # The tracked agent faces up. An agent ahead of it is above the center, an agent on its left is left.
                forward = x * np.cos(heading) + y * np.sin(heading)
                left = -x * np.sin(heading) + y * np.cos(heading)
                expected.append((width / 2 - left * renderer.scaling, height / 2 - forward * renderer.scaling))
            else:
                # World x points right on the screen and world y points up.
                expected.append((width / 2 + x * renderer.scaling, height / 2 - y * renderer.scaling))

        in_view = [(c, r) for c, r in expected if 0 <= c < width and 0 <= r < height]
        off_center = [(c, r) for c, r in in_view if abs(c - width / 2) > 60 or abs(r - height / 2) > 60]
        assert len(off_center) >= 2, "The test needs agents away from the tracked agent"

        # Every changed pixel is close to an agent, and every agent in view has changed pixels close to it.
        explained = np.zeros(len(rows), dtype=bool)
        for c, r in expected:
            near = (np.abs(columns - c) <= 50) & (np.abs(rows - r) <= 16)
            explained |= near
            if (c, r) in in_view and 50 <= c < width - 50 and 16 <= r < height - 16:
                assert near.sum() > 0
        assert explained.all()
    finally:
        env.close()


if __name__ == '__main__':
    test_manager_get_objects_keyword_filter()
    test_manager_clear_objects_function_filter()
    test_traffic_manager_global_states(TrafficMode.Trigger)
    test_get_agent_with_unknown_name()
    test_top_down_show_agent_name(False)
