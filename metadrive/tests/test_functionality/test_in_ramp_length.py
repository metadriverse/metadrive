"""
Regression test for issue 910: an in-ramp block whose length is close to RAMP_LEN must reset with traffic on.
"""
import pytest

from metadrive import MetaDriveEnv


@pytest.mark.parametrize("length", [14.8, 14.9, 15.0, 15.1, 15.2])
def test_in_ramp_length_near_ramp_len_resets(length):
    blocks = [
        None,
        dict(id="r", pre_block_socket_index=0, length=length, extension_length=30),
        dict(id="S", pre_block_socket_index=0, length=60),
    ]
    env = MetaDriveEnv(
        dict(map_config=dict(type="pg_map_file", config=blocks, lane_num=2), traffic_density=0.1, log_level=50)
    )
    try:
        env.reset(seed=0)
    finally:
        env.close()
