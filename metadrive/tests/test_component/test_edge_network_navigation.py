from metadrive.component.navigation_module.edge_network_navigation import EdgeNetworkNavigation
from metadrive.engine.asset_loader import AssetLoader
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.policy.replay_policy import ReplayEgoCarPolicy
from metadrive.utils.pg.utils import ray_localization


def test_edge_network_navigation_follows_the_vehicle():
    """
    EdgeNetworkNavigation can be reset on a vehicle and updated while the vehicle drives. It reports the lane under
    the vehicle as current_lane and moves on to the next checkpoints of its route.
    """
    env = ScenarioEnv(
        {
            "data_directory": AssetLoader.file_path("nuscenes", unix_style=False),
            "num_scenarios": 1,
            "agent_policy": ReplayEgoCarPolicy,
            "log_level": 50,
        }
    )
    try:
        env.reset(seed=0)
        vehicle = env.agent
        start_lane_index = ray_localization(
            vehicle.heading, vehicle.position, env.engine, use_heading_filter=False
        )[0][1]
        # The destination is the lane that follows the start lane.
        graph = env.current_map.road_network.graph
        destination = graph[start_lane_index].exit_lanes[0]
        assert destination in graph

        vehicle.config["destination"] = destination
        navigation = EdgeNetworkNavigation(name="test_edge_navigation", vehicle_config=vehicle.config)
        navigation.reset(vehicle)
        assert navigation.checkpoints == [start_lane_index, destination]
        navigation.update_localization(vehicle)
        assert navigation.current_lane.index == start_lane_index
        assert navigation.get_navi_info().shape == (navigation.get_navigation_info_dim(), )

        visited = {navigation.current_lane.index}
        for _ in range(60):
            env.step([0, 0])
            navigation.update_localization(vehicle)
            visited.add(navigation.current_lane.index)
        assert len(visited) > 1, "The replayed vehicle should have left the first lane"
        navigation.destroy()
    finally:
        env.close()


if __name__ == "__main__":
    test_edge_network_navigation_follows_the_vehicle()
