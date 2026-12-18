from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.vehicle.PID_controller import PIDController
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.constants import DEFAULT_AGENT


class Target:
    def __init__(self, target_lateral, target_speed_km_h):
        self.lateral = target_lateral
        self.speed_km_h = target_speed_km_h

    def go_right(self):
        self.lateral += 0.25 if self.lateral < 0.625 else 0

    def go_left(self):
        self.lateral -= 0.25 if self.lateral > 0.125 else 0

    def faster(self):
        self.speed_km_h += 10

    def slower(self):
        self.speed_km_h -= 10


def test_navigation(vis=False):
    env = MetaDriveEnv(
        {
            "num_scenarios": 10,
            "traffic_density": 0.0,
            "use_render": vis,
            "start_seed": 5,
            "map_config": {
                BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_NUM,
                BaseMap.GENERATE_CONFIG: 7,
                BaseMap.LANE_WIDTH: 3.5,
                BaseMap.LANE_NUM: 3,
            }
        }
    )
    target = Target(0.375, 30)
    o, _ = env.reset()
    if vis:
        env.engine.accept('d', target.go_right)
        env.engine.accept('a', target.go_left)
        env.engine.accept('w', target.faster)
        env.engine.accept('s', target.slower)

    steering_controller = PIDController(1.6, 0.0008, 27.3)
    acc_controller = PIDController(0.1, 0.001, 0.3)

    steering_error = o[0] - target.lateral
    steering = steering_controller.get_result(steering_error)

    acc_error = env.agents[DEFAULT_AGENT].speed_km_h - target.speed_km_h
    acc = acc_controller.get_result(acc_error)
    for i in range(1, 1000000 if vis else 2000):
        o, r, tm, tc, info = env.step([-steering, acc])
        # calculate new action

        steering_error = o[0] - target.lateral
        steering = steering_controller.get_result(steering_error)

        t_speed = target.speed_km_h if abs(o[12] - 0.5) < 0.01 else target.speed_km_h - 10
        acc_error = env.agents[DEFAULT_AGENT].speed_km_h - t_speed
        acc = acc_controller.get_result(acc_error)
        if vis:
            if i < 700:
                env.render(
                    text={
                        "W": "Target speed +",
                        "S": "Target speed -",
                        "A": "Change to left lane",
                        "D": "Change to right lane"
                    }
                )
            if i == 500:
                env.engine.on_screen_message.data.clear()
            else:
                env.render()
        if tm or tc:
            # print("Reset")
            o, _ = env.reset()

            steering_controller.reset()
            steering_error = o[0] - target.lateral
            steering = steering_controller.get_result(steering_error, o[11])

            acc_controller.reset()
            acc_error = env.agents[DEFAULT_AGENT].speed_km_h - target.speed_km_h
            acc = acc_controller.get_result(acc_error)
    env.close()


def test_auto_assign_task_from_socket_of_last_block():
    """
    When a vehicle starts on a socket road of the last block and has no destination, auto_assign_task picks the end
    of another socket of that block. It does not raise and it does not pick the road the vehicle starts on.
    """
    for map_string in ["X", "O", "T"]:
        env = MetaDriveEnv({"map": map_string, "num_scenarios": 1, "traffic_density": 0.0, "log_level": 50})
        try:
            env.reset()
            current_map = env.current_map
            sockets = current_map.blocks[-1].get_socket_list()
            assert len(sockets) >= 2
            for socket in sockets:
                start_road = socket.positive_road
                other_ends = [s.positive_road.end_node for s in sockets if s is not socket]
                for seed in range(10):
                    destination = NodeNetworkNavigation.auto_assign_task(
                        current_map, (start_road.start_node, start_road.end_node, 0), None, seed
                    )
                    assert destination in other_ends
        finally:
            env.close()


if __name__ == "__main__":
    test_navigation(vis=True)
