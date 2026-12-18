import numpy as np
import pytest

from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.obs import image_obs
from metadrive.obs.image_obs import ImageObservation


class _FakeCamera:
    """Stands in for a camera sensor. It returns a fixed frame, so the test needs no rendering."""
    def __init__(self, frame):
        self.frame = frame

    def perceive(self, to_float, new_parent_node=None, position=None, hpr=None):
        """Return the frame as a real camera does: float32 in [0, 1] if to_float is True, else uint8 in [0, 255]."""
        return self.frame.astype(np.float32) / 255 if to_float else self.frame


class _FakeEngine:
    """Stands in for the engine. It only hands out the fake camera."""
    def __init__(self, camera):
        self.camera = camera

    def get_sensor(self, name):
        """Return the fake camera for any sensor name."""
        return self.camera


@pytest.mark.parametrize("norm_pixel", [True, False])
def test_image_obs_dtype_after_reset(norm_pixel, monkeypatch):
    """After reset(), the image stack has the dtype of the observation space, and observe() returns a member of it."""
    width, height = 8, 6
    config = dict(image_on_cuda=False, stack_size=3, sensors=dict(rgb_camera=(RGBCamera, width, height)))
    frame = np.full((height, width, 3), 200, dtype=np.uint8)
    monkeypatch.setattr(image_obs.ImageObservation, "engine", _FakeEngine(_FakeCamera(frame)))

    obs = ImageObservation(config, "rgb_camera", norm_pixel)
    space = obs.observation_space
    assert obs.state.dtype == space.dtype

    obs.reset(env=None)
    assert obs.state.dtype == space.dtype
    image = obs.observe()
    assert image.dtype == space.dtype
    assert space.contains(image)
