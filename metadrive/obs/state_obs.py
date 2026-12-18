import gymnasium as gym
import numpy as np

from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.obs.observation_base import BaseObservation
from metadrive.utils.math import clip, norm


class StateObservation(BaseObservation):
    """
    Use vehicle state info and navigation info as input. The lidar point cloud is added by LidarStateObservation.
    """
    ego_state_obs_dim = 6

    def __init__(self, config):
        if config["vehicle_config"]["navigation_module"]:
            navi_dim = config["vehicle_config"]["navigation_module"].get_navigation_info_dim()
        else:
            navi_dim = 0
        self.navi_dim = navi_dim
        super(StateObservation, self).__init__(config)

    @property
    def observation_space(self):
        # Navi info + Other states
        shape = self.ego_state_obs_dim + self.navi_dim + self.get_line_detector_dim()
        if self.config["random_agent_model"]:
            shape += 2
        return gym.spaces.Box(-0.0, 1.0, shape=(shape, ), dtype=np.float32)

    def observe(self, vehicle):
        """
        Every entry is in [0, 1].
        Ego states: [
                    [Vehicle length, vehicle width], only if random_agent_model is True,

                    [Distance to the left edge of the lanes of the current route section,
                    Distance to their right edge], if the side detector is off (num_lasers is 0), else:
                    [Side_detector cloud_points]

                    Difference of heading between ego vehicle and current lane (0.5 if they are parallel),
                    Current speed,
                    Current steering,
                    Steering of the latest action,
                    Throttle/brake of the latest action,
                    Yaw Rate,

                     [Lateral Position on current lane (0.5 at the lane center, smaller on the left side)],
                     if the lane_line detector is off (num_lasers is 0), else:
                     [lane_line_detector cloud points]
                    ], dim = 9 with the default config
        Navi info, when the navigation module is NodeNetworkNavigation or EdgeNetworkNavigation: [
                    Projection of distance between ego vehicle and checkpoint on ego vehicle's heading direction,
                    Projection of distance between ego vehicle and checkpoint on ego vehicle's side direction,
                    Radius of the lane whose end node is the checkpoint (0 if this lane is straight),
                    Clockwise (1) or anticlockwise (0) (0.5 if lane is straight),
                    Angle of the lane (0.5 if lane is straight)
                   ] * 2, dim = 10
        Since agent observes current lane info and next lane info, and two checkpoints exist, the dimension of navi
        info is 10. TrajectoryNavigation, the module of ScenarioEnv, returns 22 values of its own instead.
        :param vehicle: BaseVehicle
        :return: Vehicle State + Navigation information
        """
        ego_state = self.vehicle_state(vehicle)
        if self.navi_dim > 0:
            navi_info = vehicle.navigation.get_navi_info()
            ret = np.concatenate([ego_state, navi_info])
        else:
            ret = np.asarray(ego_state)
        return ret.astype(np.float32)

    def vehicle_state(self, vehicle):
        """
        Wrap vehicle states to list
        """
        # update out of road
        info = []
        if self.config["random_agent_model"]:
            # The length of the target vehicle
            info.append(clip(vehicle.LENGTH / vehicle.MAX_LENGTH, 0.0, 1.0))

            # The width of the target vehicle
            info.append(clip(vehicle.WIDTH / vehicle.MAX_WIDTH, 0.0, 1.0))

        if vehicle.config["side_detector"]["num_lasers"] > 0 and vehicle.config["side_detector"]["distance"] > 0:

            # If side detector (a Lidar scanning road borders) is turn on, then add the cloud points of side detector
            info += self.engine.get_sensor("side_detector").perceive(
                vehicle,
                num_lasers=vehicle.config["side_detector"]["num_lasers"],
                distance=vehicle.config["side_detector"]["distance"],
                physics_world=vehicle.engine.physics_world.static_world,
                show=vehicle.config["show_side_detector"],
            ).cloud_points

        else:

            # If the side detector is turn off, then add the distance to left and right road borders as state.
            lateral_to_left, lateral_to_right, = vehicle.dist_to_left_side, vehicle.dist_to_right_side
            if self.engine.current_map:
                total_width = float((self.engine.current_map.MAX_LANE_NUM + 1) * self.engine.current_map.MAX_LANE_WIDTH)
            else:
                total_width = 100
            lateral_to_left /= total_width
            lateral_to_right /= total_width
            info += [clip(lateral_to_left, 0.0, 1.0), clip(lateral_to_right, 0.0, 1.0)]

        if vehicle.navigation is None or vehicle.navigation.current_ref_lanes is None:
            # TODO LQY, consider adding observations
            info += [0] * 5
        else:
            current_reference_lane = vehicle.navigation.current_ref_lanes[-1]
            info += [

                # The cosine of the angle between the vehicle heading and the lateral direction of the lane, mapped
                # from [-1, 1] to [0, 1]. It is 0.5 when the vehicle heading is parallel to the lane.
                vehicle.heading_diff(current_reference_lane),

                # The velocity of target vehicle
                clip((vehicle.speed_km_h + 1) / (vehicle.max_speed_km_h + 1), 0.0, 1.0),

                # Current steering
                clip((vehicle.steering / vehicle.MAX_STEERING + 1) / 2, 0.0, 1.0),

                # The latest action given to the vehicle: steering, then throttle/brake, each mapped from [-1, 1]
                # to [0, 1]
                clip((vehicle.last_current_action[1][0] + 1) / 2, 0.0, 1.0),
                clip((vehicle.last_current_action[1][1] + 1) / 2, 0.0, 1.0)
            ]

        # Yaw rate: the angle in radians between the heading now and the heading one step before, divided by 0.1.
        # The result is clipped to [0, 1]. The turning direction is not encoded. The divisor is fixed and does not
        # follow physics_world_step_size or decision_repeat.
        heading_dir_last = vehicle.last_heading_dir
        heading_dir_now = vehicle.heading
        cos_beta = heading_dir_now.dot(heading_dir_last) / (norm(*heading_dir_now) * norm(*heading_dir_last))
        beta_diff = np.arccos(clip(cos_beta, 0.0, 1.0))
        yaw_rate = beta_diff / 0.1
        info.append(clip(yaw_rate, 0.0, 1.0))

        if vehicle.config["lane_line_detector"]["num_lasers"] > 0 \
                and vehicle.config["lane_line_detector"]["distance"] > 0:

            # If lane line detector (a Lidar scanning current lane borders) is turn on,
            # then add the cloud points of lane line detector
            info += self.engine.get_sensor("lane_line_detector").perceive(
                vehicle,
                vehicle.engine.physics_world.static_world,
                num_lasers=vehicle.config["lane_line_detector"]["num_lasers"],
                distance=vehicle.config["lane_line_detector"]["distance"],
                show=vehicle.config["show_lane_line_detector"],
            ).cloud_points

        else:

            # If the lane line detector is turn off, then add the offset of current position
            # against the central of current lane to the state. The value is 0.5 when the vehicle is centered in the
            # lane. It is below 0.5 on the left side of the lane center and above 0.5 on the right side.
            _, lateral = vehicle.lane.local_coordinates(vehicle.position)
            max_lane_width = vehicle.navigation.map.MAX_LANE_WIDTH if vehicle.navigation.map else 10
            info.append(clip((lateral * 2 / max_lane_width + 1.0) / 2.0, 0.0, 1.0))

        return info

    def get_line_detector_dim(self):
        dim = 0
        dim += 2 if self.config["vehicle_config"]["side_detector"]["num_lasers"] == 0 else \
            self.config["vehicle_config"]["side_detector"]["num_lasers"]
        dim += 1 if self.config["vehicle_config"]["lane_line_detector"]["num_lasers"] == 0 else \
            self.config["vehicle_config"]["lane_line_detector"]["num_lasers"]
        return dim


class LidarStateObservation(BaseObservation):
    """
    This observation uses lidar to detect moving objects
    """
    def __init__(self, config):
        self.state_obs = StateObservation(config)
        super(LidarStateObservation, self).__init__(config)
        self.cloud_points = None
        self.detected_objects = None

    @property
    def observation_space(self):
        shape = list(self.state_obs.observation_space.shape)
        if self.config["vehicle_config"]["lidar"]["num_lasers"] > 0 and self.config["vehicle_config"]["lidar"][
                "distance"] > 0:
            # Number of lidar rays and distance should be positive!
            lidar_dim = self.config["vehicle_config"]["lidar"][
                "num_lasers"] + self.config["vehicle_config"]["lidar"]["num_others"] * 4
            if self.config["vehicle_config"]["lidar"]["add_others_navi"]:
                lidar_dim += self.config["vehicle_config"]["lidar"]["num_others"] * 4
            shape[0] += lidar_dim
        return gym.spaces.Box(-0.0, 1.0, shape=tuple(shape), dtype=np.float32)

    def observe(self, vehicle):
        """
        State observation + Navi info + closest vehicles' info + Lidar points ,
        Definition of State Observation and Navi information can be found in **class StateObservation**
        Other vehicles' info: [
                              Projection of distance between ego and another vehicle on ego vehicle's heading direction,
                              Projection of distance between ego and another vehicle on ego vehicle's side direction,
                              Projection of speed between ego and another vehicle on ego vehicle's heading direction,
                              Projection of speed between ego and another vehicle on ego vehicle's side direction,
                              ] * num_others, dim = 4 * num_others. num_others is a key of the lidar config and is
                              0 by default, so this part is empty by default. With add_others_navi=True each vehicle
                              takes 8 entries instead of 4.

        Lidar points: num_lasers lidar points surrounding vehicle (240 by default), starting from the vehicle head
        and going counterclockwise when seen from above, so the first rays after the head point to the left

        :param vehicle: BaseVehicle
        :return: observation. With the default config of MetaDriveEnv it has 9 + 10 + 0 + 240 = 259 entries.
        """
        state = self.state_observe(vehicle)
        other_v_info = self.lidar_observe(vehicle)
        self.current_observation = np.concatenate((state, np.asarray(other_v_info)))
        ret = self.current_observation
        return ret.astype(np.float32)

    def state_observe(self, vehicle):
        return self.state_obs.observe(vehicle)

    def lidar_observe(self, vehicle):
        other_v_info = []
        if vehicle.config["lidar"]["num_lasers"] > 0 and vehicle.config["lidar"]["distance"] > 0:
            cloud_points, detected_objects = self.engine.get_sensor("lidar").perceive(
                vehicle,
                physics_world=self.engine.physics_world.dynamic_world,
                num_lasers=vehicle.config["lidar"]["num_lasers"],
                distance=vehicle.config["lidar"]["distance"],
                show=vehicle.config["show_lidar"],
            )
            if vehicle.config["lidar"]["num_others"] > 0:
                other_v_info += self.engine.get_sensor("lidar").get_surrounding_vehicles_info(
                    vehicle, detected_objects, vehicle.config["lidar"]["distance"],
                    vehicle.config["lidar"]["num_others"], vehicle.config["lidar"]["add_others_navi"]
                )
            other_v_info += self._add_noise_to_cloud_points(
                cloud_points,
                gaussian_noise=vehicle.config["lidar"]["gaussian_noise"],
                dropout_prob=vehicle.config["lidar"]["dropout_prob"]
            )
            self.cloud_points = cloud_points
            self.detected_objects = detected_objects
        return other_v_info

    def _add_noise_to_cloud_points(self, points, gaussian_noise, dropout_prob):
        # The noise is drawn from the global numpy random state, not from the generator seeded by the env.
        if gaussian_noise > 0.0:
            points = np.asarray(points)
            points = np.clip(points + np.random.normal(loc=0.0, scale=gaussian_noise, size=points.shape), 0.0, 1.0)

        if dropout_prob > 0.0:
            assert dropout_prob <= 1.0
            points = np.asarray(points)
            points[np.random.uniform(0, 1, size=points.shape) < dropout_prob] = 0.0

        return list(points)

    def destroy(self):
        """
        Clear allocated memory
        """
        self.state_obs.destroy()
        super(LidarStateObservation, self).destroy()
        self.cloud_points = None
        self.detected_objects = None
