from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.envs.metadrive_env import MetaDriveEnv


def test_auto_assign_task_start_on_socket_of_last_block():
    """
    When no destination is given and the vehicle starts on a socket road of the last block, a destination is still
    returned for every seed. The last block of map "X" has three sockets.
    """
    env = MetaDriveEnv(dict(map="X", traffic_density=0, log_level=50))
    try:
        env.reset(seed=0)
        current_map = env.current_map
        sockets = current_map.blocks[-1].get_socket_list()
        assert len(sockets) == 3
        end_nodes = {socket.positive_road.end_node for socket in sockets}
        for socket in sockets:
            start = (socket.positive_road.start_node, socket.positive_road.end_node, 0)
            destinations = set()
            for seed in range(60):
                destination = NodeNetworkNavigation.auto_assign_task(current_map, start, None, seed)
                assert destination in end_nodes
                destinations.add(destination)
            # With three sockets, the socket of the start road is never the destination.
            assert socket.positive_road.end_node not in destinations
    finally:
        env.close()


def test_bfs_paths_unknown_start_node():
    """bfs_paths yields one empty path for a start node that is not in the graph, and then stops."""
    env = MetaDriveEnv(dict(map="X", traffic_density=0, log_level=50))
    try:
        env.reset(seed=0)
        road_network = env.current_map.road_network
        goal = env.current_map.blocks[-1].get_socket_list()[0].positive_road.end_node
        assert list(road_network.bfs_paths("not_a_node", goal)) == [[]]
        num_nodes = len(road_network.graph)
        assert road_network.remove_all_roads("not_a_node", goal) == []
        assert len(road_network.graph) == num_nodes
        # A node that is added to the graph after the empty path is still searched.
        start = env.agent.lane_index[0]
        expected = [["not_a_node"] + path for path in road_network.bfs_paths(start, goal)]
        assert len(expected) > 0
        paths = road_network.bfs_paths("not_a_node", goal)
        assert next(paths) == []
        road_network.graph["not_a_node"] = {start: []}
        assert list(paths) == expected
    finally:
        env.close()


def test_reset_uses_vehicle_random_seed():
    """
    When reset() is called without an explicit random_seed, NodeNetworkNavigation assigns destinations using
    vehicle.random_seed instead of engine.global_random_seed, while keeping explicit seeds and None fallback.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    from metadrive.component.navigation_module import node_network_navigation as nnn
    from metadrive.component.road_network.node_road_network import NodeRoadNetwork
    from metadrive.component.vehicle.base_vehicle import BaseVehicle

    class _FakeSocket:
        """Minimal PGBlockSocket stand-in for testing destination selection."""
        def __init__(self, start_node, end_node):
            """Store positive and negative road endpoints for the socket."""
            self.positive_road = SimpleNamespace(start_node=start_node, end_node=end_node)
            self.negative_road = SimpleNamespace(start_node=end_node, end_node=start_node)

        def is_socket_node(self, node):
            """Return True when node is either endpoint of this socket."""
            return node in (self.positive_road.start_node, self.positive_road.end_node)

    sockets = [_FakeSocket("X", "E1"), _FakeSocket("X", "E2"), _FakeSocket("X", "E3")]
    fake_map = SimpleNamespace(
        blocks=[SimpleNamespace(get_socket_list=lambda: list(sockets))],
        road_network_type=NodeRoadNetwork,
    )
    lane = SimpleNamespace(index=("a", "b", 0))
    global_seed = 0

    class _TestNavigation(NodeNetworkNavigation):
        """NodeNetworkNavigation subclass with stubbed engine and map attributes."""
        engine = SimpleNamespace(global_random_seed=global_seed)
        map = fake_map

    def _run_reset(vehicle_kwargs, reset_kwargs=None, via_vehicle=False):
        """Run navigation reset directly or via BaseVehicle.reset_navigation and return the chosen destination."""
        nav = object.__new__(_TestNavigation)
        vehicle = SimpleNamespace(
            heading=0,
            spawn_place=None,
            navigation=nav,
            config=dict(navigation_module=NodeNetworkNavigation, spawn_lane_index=None, destination=None),
            **vehicle_kwargs,
        )
        patch_loc = patch.object(nnn, "ray_localization", return_value=[(lane, lane.index, 0)])
        patch_route = patch.object(_TestNavigation, "set_route")
        patch_update = patch.object(_TestNavigation, "update_localization")
        with patch_loc, patch_route as mock_set_route, patch_update:
            if via_vehicle:
                BaseVehicle.reset_navigation(vehicle)
            else:
                nav.reset(vehicle, **(reset_kwargs or {}))
        return mock_set_route.call_args.args[1]

    vehicle_seeds = (35440, 22862, 56390)
    expected_from_vehicle_seeds = [
        NodeNetworkNavigation.auto_assign_task(fake_map, lane.index, None, seed) for seed in vehicle_seeds
    ]
    assert len(set(expected_from_vehicle_seeds)) > 1

    chosen = [_run_reset({"random_seed": seed}, via_vehicle=True) for seed in vehicle_seeds]
    assert chosen == expected_from_vehicle_seeds

    # Repeatability: resetting with the same vehicle seed picks the same destination.
    chosen_repeat = [_run_reset({"random_seed": seed}, via_vehicle=True) for seed in vehicle_seeds]
    assert chosen_repeat == chosen

    # Falsy vehicle seed 0 takes precedence over global_random_seed.
    _TestNavigation.engine = SimpleNamespace(global_random_seed=22862)
    seed_zero_expected = NodeNetworkNavigation.auto_assign_task(fake_map, lane.index, None, 0)
    seed_global_expected = NodeNetworkNavigation.auto_assign_task(fake_map, lane.index, None, 22862)
    assert seed_zero_expected != seed_global_expected
    assert _run_reset({"random_seed": 0}) == seed_zero_expected

    # Explicit random_seed overrides vehicle.random_seed.
    assert _run_reset({"random_seed": 0}, reset_kwargs={"random_seed": 22862}) == seed_global_expected

    # Missing or None vehicle.random_seed falls back to engine.global_random_seed.
    assert _run_reset({"random_seed": None}) == seed_global_expected
    assert _run_reset({}) == seed_global_expected


def test_traffic_vehicles_receive_distinct_repeatable_destinations():
    """
    On map "SX" in basic traffic mode, positive-road traffic vehicles spawned by PGTrafficManager receive multiple
    distinct exit destinations, and repeated resets with seed 0 assign identical destinations across initial spawn
    and recycled vehicle reuse.
    """
    from metadrive.component.road_network import Road

    def _positive_traffic_destinations(env):
        """Return lane index, spawn longitude, and destination end node for each positive-road traffic vehicle."""
        return [
            (v.lane_index, v.config["spawn_longitude"], v.navigation.final_road.end_node)
            for v in env.engine.traffic_manager.traffic_vehicles
            if not Road(*v.navigation.spawn_road).is_negative_road()
        ]

    env = MetaDriveEnv(dict(map="SX", traffic_density=0.4, traffic_mode="basic", log_level=50))
    try:
        env.reset(seed=0)
        end_nodes = {socket.positive_road.end_node for socket in env.current_map.blocks[-1].get_socket_list()}
        assert len(end_nodes) == 3
        first_assignments = _positive_traffic_destinations(env)
        first_vehicle_ids = {id(v) for v in env.engine.traffic_manager.traffic_vehicles} | {id(env.agent)}
        assert len(first_assignments) > 1
        assert all(dest in end_nodes for _, _, dest in first_assignments)
        assert len({dest for _, _, dest in first_assignments}) > 1

        # Second reset with the same seed reuses buffered vehicles from engine._dying_objects.
        env.reset(seed=0)
        second_assignments = _positive_traffic_destinations(env)
        second_traffic_ids = {id(v) for v in env.engine.traffic_manager.traffic_vehicles}
        assert second_traffic_ids <= first_vehicle_ids
        assert second_assignments == first_assignments
    finally:
        env.close()


if __name__ == "__main__":
    test_auto_assign_task_start_on_socket_of_last_block()
    test_bfs_paths_unknown_start_node()
    test_reset_uses_vehicle_random_seed()
    test_traffic_vehicles_receive_distinct_repeatable_destinations()
