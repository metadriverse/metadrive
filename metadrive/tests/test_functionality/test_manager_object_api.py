import pytest

from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.constants import TARGET_VEHICLES, TRAFFIC_VEHICLES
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


if __name__ == '__main__':
    test_manager_get_objects_keyword_filter()
    test_manager_clear_objects_function_filter()
    test_traffic_manager_global_states(TrafficMode.Trigger)
    test_get_agent_with_unknown_name()
    test_top_down_show_agent_name(False)
