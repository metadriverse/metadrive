"""Test of verify_installation, the function behind metadrive.examples.verify_headless_installation."""
import pytest

from metadrive.tests import test_installation


class _BrokenEnv:
    """
    Stands in for MetaDriveEnv. Its reset always fails, as if the physics world could not start.
    """
    def __init__(self, config=None):
        """
        Accept and ignore the config.
        """
        self.closed = False

    def reset(self):
        """
        Fail in the same place where a broken installation fails.
        """
        raise RuntimeError("physics world can not start")

    def close(self):
        """
        Record that the environment was closed.
        """
        self.closed = True


def test_verify_installation_stops_after_physics_failure(monkeypatch):
    """
    When the physics check fails, verify_installation must exit and must not go on to capture camera images.
    """
    captured = []
    monkeypatch.setattr(test_installation, "MetaDriveEnv", _BrokenEnv)
    monkeypatch.setattr(test_installation, "capture_headless_image", lambda *args, **kwargs: captured.append(args))
    with pytest.raises(SystemExit):
        test_installation.verify_installation()
    assert captured == []
