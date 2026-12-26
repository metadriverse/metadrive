from types import SimpleNamespace

from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.edge_road_network import EdgeRoadNetwork
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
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


def test_bfs_paths_follow_the_insertion_order():
    """Routes of equal length come in the order of the connections, not in the order of a set of strings."""
    middle = ["n{}".format(i) for i in range(10)]
    node_network = NodeRoadNetwork()
    edge_network = EdgeRoadNetwork()
    for start, ends in [("start", middle)] + [(name, ["goal"]) for name in middle] + [("goal", [])]:
        for end in ends:
            node_network.add_lane(start, end, None)
        edge_network.add_lane(
            SimpleNamespace(index=start, entry_lanes=[], exit_lanes=ends, left_lanes=[], right_lanes=[])
        )
    expected = [["start", name, "goal"] for name in middle]
    assert list(node_network.bfs_paths("start", "goal")) == expected
    assert list(edge_network.bfs_paths("start", "goal")) == expected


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
    test_bfs_paths_follow_the_insertion_order()
    test_auto_assign_task_start_on_socket_of_last_block()
    test_bfs_paths_unknown_start_node()
