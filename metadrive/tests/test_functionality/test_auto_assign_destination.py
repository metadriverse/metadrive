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


if __name__ == "__main__":
    test_auto_assign_task_start_on_socket_of_last_block()
    test_bfs_paths_unknown_start_node()
