"""Test of the value that a PG block returns after it is built."""
from metadrive.component.pgblock.curve import Curve
from metadrive.component.pgblock.first_block import FirstPGBlock
from metadrive.component.pgblock.straight import Straight
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.engine.asset_loader import initialize_asset_loader
from metadrive.tests.vis_block.vis_block_base import TestBlock
from metadrive.utils.pg.utils import check_lane_on_road


def test_construct_block_result_without_intersection_check():
    """
    A block that does not cross any road reports success, with the intersection check switched on or off.
    """
    test = TestBlock(window_type="none")
    try:
        initialize_asset_loader(test)
        for ignore in (False, True):
            network = NodeRoadNetwork()
            block = FirstPGBlock(network, 3.5, 2, test.render, test.world, 30, ignore_intersection_checking=ignore)
            for index, block_type in enumerate((Straight, Curve), 1):
                block = block_type(index, block.get_socket(0), network, index, ignore_intersection_checking=ignore)
                assert block.construct_block(test.render, test.world) is True, (ignore, block_type)
                lane = block.positive_basic_lane
                assert check_lane_on_road(network, lane, ignore_intersection_checking=True) is False
    finally:
        test.close()


if __name__ == "__main__":
    test_construct_block_result_without_intersection_check()
