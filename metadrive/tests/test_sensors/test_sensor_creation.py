from panda3d.core import NodePath, Vec3

from metadrive.component.sensors.mini_map import MiniMap
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.constants import DEFAULT_SENSOR_HPR, DEFAULT_SENSOR_OFFSET
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.obs.state_obs import LidarStateObservation


def test_creation():
    """
    Test sensor creation.
    """

    # image_observation: True, use_render: True, request main_camera
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "vehicle_config": dict(image_source="main_camera"),
            "interface_panel": ["rgb", "main_camera", "dashboard"],
            "image_observation": True,
            "use_render": True,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "main_camera", "dashboard"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb", "dashboard"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: True, use_render: False, request main_camera, dashboard
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "vehicle_config": dict(image_source="main_camera"),
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": True,
            "use_render": False,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "dashboard", "main_camera"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb", "dashboard"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: False
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
            },
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": False,  # it is a switch telling metadrive to use rgb as observation
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {"lidar", "side_detector", "lane_line_detector"} == env.engine.sensors.keys()
    assert env.config["interface_panel"] == []
    assert env.engine.main_window_disabled
    env.close()

    # image_observation: False, request main_camera
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": False,  # it is a switch telling metadrive to use rgb as observation
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {"lidar", "side_detector", "lane_line_detector"} == env.engine.sensors.keys()
    assert env.config["interface_panel"] == []
    assert env.engine.main_window_disabled
    env.close()

    # image_observation: False, use_render: True
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
            },
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": False,
            "use_render": True,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "main_camera", "dashboard"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb", "dashboard"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: True, use_render: False
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
            },
            "vehicle_config": dict(image_source="rgb"),
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": True,
            "use_render": False,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {"lidar", "side_detector", "lane_line_detector", "semantic", "rgb"
                                            } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == []
    assert env.engine.main_window_disabled
    env.close()

    # image_observation: True, use_render: True
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
            },
            "vehicle_config": dict(image_source="rgb"),
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": True,
            "use_render": True,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "dashboard", "main_camera"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb", "dashboard"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: True, use_render: False, request main_camera
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "vehicle_config": dict(image_source="rgb"),
            "interface_panel": ["rgb", "dashboard"],
            "image_observation": True,
            "use_render": False,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "dashboard", "main_camera"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb", "dashboard"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: False, use_render: True, request main_camera
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "vehicle_config": dict(image_source="main_camera"),
            "interface_panel": ["rgb", "main_camera"],
            "image_observation": False,
            "use_render": True,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar", "side_detector", "lane_line_detector", "semantic", "rgb", "main_camera"
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == ["rgb"]
    assert not env.engine.main_window_disabled
    env.close()

    # image_observation: False, use_render: False, request main_camera
    env = MetaDriveEnv(
        {
            "show_terrain": False,
            "window_size": (16, 16),
            "sensors": {
                "semantic": (SemanticCamera, 400, 300),
                "rgb": (RGBCamera, 400, 300),
                "main_camera": (),
            },
            "vehicle_config": dict(image_source="main_camera"),
            "interface_panel": ["rgb", "main_camera"],
            "image_observation": False,
            "use_render": False,
        }
    )
    env.reset()
    assert env.config["sensors"].keys() == {
        "lidar",
        "side_detector",
        "lane_line_detector",
    } == env.engine.sensors.keys()
    assert env.config["interface_panel"] == []
    assert env.engine.main_window_disabled
    env.close()


def test_minimap_pose():
    env = MetaDriveEnv(
        dict(
            image_observation=True,
            map="S",
            traffic_density=0.0,
            show_terrain=False,
            agent_observation=LidarStateObservation,
            sensors=dict(above=(MiniMap, 64, 32, 55), front=(RGBCamera, 64, 32)),
        )
    )

    expected = NodePath("expected")
    expected.setZ(55)
    expected.lookAt(20, 0, 0)

    def check_pose():
        cam = env.engine.get_sensor("above").get_cam()
        assert cam.getParent() == env.agent.origin
        assert tuple(cam.getPos()) == (0, 0, 55)
        assert cam.getHpr().almostEqual(expected.getHpr())
        front = env.engine.get_sensor("front").get_cam()
        assert front.getParent() == env.agent.origin
        assert front.getPos().almostEqual(Vec3(*DEFAULT_SENSOR_OFFSET))
        assert front.getHpr().almostEqual(Vec3(*DEFAULT_SENSOR_HPR))

    try:
        env.reset(seed=0)
        check_pose()
        above = env.engine.get_sensor("above")
        above.track(env.agent.origin, (0, 0, 80), (0, -90, 0))
        assert above.get_cam().getZ() == 80
        env.reset(seed=0)
        check_pose()
        env.switch_to_top_down_view()
        above.track(env.agent.origin, (0, 0, 80), (0, -90, 0))
        env.switch_to_third_person_view()
        check_pose()
    finally:
        env.close()


if __name__ == '__main__':
    test_creation()
