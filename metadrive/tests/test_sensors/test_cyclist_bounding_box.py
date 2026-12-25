from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_participants.cyclist import CyclistBoundingBox
from metadrive.envs.metadrive_env import MetaDriveEnv


def test_reuse_cyclist_bounding_box_with_rendering():
    """Spawning a box again after clearing it takes the object from the pool and resets it."""
    env = MetaDriveEnv(
        dict(
            image_observation=True,
            sensors=dict(rgb_camera=(RGBCamera, 84, 84)),
            vehicle_config=dict(image_source="rgb_camera"),
            num_scenarios=1,
            map=1
        )
    )
    try:
        env.reset()
        config = dict(position=[10, 0], heading_theta=0, width=1.0, length=2.0, height=1.5)
        cyclist = env.engine.spawn_object(CyclistBoundingBox, **config)
        env.engine.clear_objects([cyclist.id])

        # The second spawn takes the cleared object from the pool and calls reset()
        reused = env.engine.spawn_object(CyclistBoundingBox, **config)
        assert reused is cyclist
    finally:
        env.close()


if __name__ == "__main__":
    test_reuse_cyclist_bounding_box_with_rendering()
