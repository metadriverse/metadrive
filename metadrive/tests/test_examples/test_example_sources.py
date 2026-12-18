"""Checks on the source code of the example scripts that need no window."""
import ast
import os

import numpy as np
import pytest

from metadrive import MetaDrive_PACKAGE_DIR

examples_dir_path = os.path.join(MetaDrive_PACKAGE_DIR, "examples")
example_files = sorted(
    os.path.join(root, name) for root, _, names in os.walk(examples_dir_path) for name in names if name.endswith(".py")
)


def _parse(path):
    """
    Parse one example file into a syntax tree, without running it.
    """
    with open(path, "r") as f:
        return ast.parse(f.read(), filename=path)


def test_safe_env_example_uses_safe_metadrive_env():
    """
    The Safe RL example must build SafeMetaDriveEnv itself and must not borrow an environment from metadrive.tests.
    """
    path = os.path.join(examples_dir_path, "drive_in_safe_metadrive_env.py")
    imported_names = set()
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("metadrive.tests"), (path, node.lineno)
            imported_names.update(alias.name for alias in node.names)
    assert "SafeMetaDriveEnv" in imported_names


@pytest.mark.parametrize("path", example_files, ids=[os.path.basename(p) for p in example_files])
def test_example_sensor_name_matches_class(path):
    """
    In a "sensors" config written as {"name": (SensorClass, ...)}, the sensor named "rgb_camera" must be an
    RGBCamera and the sensor named "depth_camera" must be a DepthCamera.
    """
    expected = {"rgb_camera": "RGBCamera", "depth_camera": "DepthCamera"}
    for node in ast.walk(_parse(path)):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant) and key.value in expected):
                continue
            if isinstance(value, ast.Tuple) and len(value.elts) > 0 and isinstance(value.elts[0], ast.Name):
                assert value.elts[0].id == expected[key.value], (path, key.lineno)


def test_torch_value_uses_given_weights():
    """
    torch_value must compute the value from the weights passed to it.
    """
    torch = pytest.importorskip("torch")
    from metadrive.examples.ppo_expert.torch_expert import torch_value, device

    weights = {
        "default_policy/fc_value_1/kernel": torch.zeros(275, 256),
        "default_policy/fc_value_1/bias": torch.zeros(256),
        "default_policy/fc_value_2/kernel": torch.zeros(256, 256),
        "default_policy/fc_value_2/bias": torch.zeros(256),
        "default_policy/value_out/kernel": torch.zeros(256, 1),
        "default_policy/value_out/bias": torch.full((1, ), 3.0),
    }
    weights = {k: v.to(device) for k, v in weights.items()}
    value = torch_value(np.zeros(275, dtype=np.float32), weights)
    np.testing.assert_allclose(value, [3.0])


if __name__ == '__main__':
    test_safe_env_example_uses_safe_metadrive_env()
    for p in example_files:
        test_example_sensor_name_matches_class(p)
