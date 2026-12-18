from metadrive.component.pgblock.ramp import InRampOnStraight, OutRampOnStraight, Ramp
from metadrive.component.pgblock.tollgate import TollGate
from metadrive.envs.metadrive_env import MetaDriveEnv


def _overspeed_at(vehicle, lane, speed_m_s):
    """
    Put the vehicle in the middle of the lane with the given speed in m/s and return vehicle.overspeed.
    """
    middle = lane.length / 2
    vehicle.set_position(lane.position(middle, 0))
    vehicle.set_heading_theta(lane.heading_theta_at(middle))
    vehicle.navigation.update_localization(vehicle)
    assert vehicle.lane is lane
    vehicle.set_velocity(vehicle.heading, speed_m_s)
    return vehicle.overspeed


def test_speed_limit_of_ramp_and_tollgate():
    """
    The ramp limit is 12 m/s and the toll gate limit is 3 m/s. BaseVehicle.overspeed and the exported map feature
    "speed_limit_kmh" both read lane.speed_limit in km/h, so a vehicle is over the limit only above these two speeds.
    """
    env = MetaDriveEnv({"map": "rR$", "num_scenarios": 1, "traffic_density": 0.0, "use_render": False, "log_level": 50})
    try:
        env.reset()
        vehicle = env.agent
        in_ramp_block, out_ramp_block, toll_block = env.current_map.blocks[1:4]
        assert isinstance(in_ramp_block, InRampOnStraight) and isinstance(out_ramp_block, OutRampOnStraight)
        assert isinstance(toll_block, TollGate)

        ramp_lanes = []
        for block in [in_ramp_block, out_ramp_block]:
            lanes = [lane for lane in block.block_network.get_all_lanes() if lane.speed_limit == Ramp.SPEED_LIMIT]
            assert len(lanes) > 0
            ramp_lanes += lanes
        toll_lanes = toll_block.block_network.get_all_lanes()
        assert len(toll_lanes) > 0

        for lane in ramp_lanes:
            assert not _overspeed_at(vehicle, lane, 11)
            assert _overspeed_at(vehicle, lane, 13)
        for lane in toll_lanes:
            assert lane.speed_limit == TollGate.SPEED_LIMIT
            assert not _overspeed_at(vehicle, lane, 2.5)
            assert _overspeed_at(vehicle, lane, 3.5)

        exported = env.current_map.get_map_features()
        for lane in ramp_lanes:
            assert abs(exported[str(lane.index)]["speed_limit_kmh"] / 3.6 - 12) < 1e-6
        for lane in toll_lanes:
            assert abs(exported[str(lane.index)]["speed_limit_kmh"] / 3.6 - 3) < 1e-6
    finally:
        env.close()


if __name__ == "__main__":
    test_speed_limit_of_ramp_and_tollgate()
