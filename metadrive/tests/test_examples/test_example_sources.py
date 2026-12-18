"""Checks on the example scripts and the example notebook that need no window."""
import ast
import json
import os

import numpy as np
import pytest

from metadrive import MetaDrive_PACKAGE_DIR

examples_dir_path = os.path.join(MetaDrive_PACKAGE_DIR, "examples")


def _parse(path):
    """
    Parse one example file into a syntax tree, without running it.
    """
    with open(path, "r") as f:
        return ast.parse(f.read(), filename=path)


def test_evaluate_expert_imports_names_that_exist():
    """
    Every name that ppo_expert/_evaluate_expert.py imports from the metadrive package must exist there.
    The script itself needs ray, so only its source is read.
    """
    import metadrive

    path = os.path.join(examples_dir_path, "ppo_expert", "_evaluate_expert.py")
    checked = 0
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.ImportFrom) and node.module == "metadrive":
            for alias in node.names:
                assert hasattr(metadrive, alias.name), (alias.name, node.lineno)
                checked += 1
    assert checked > 0


def test_notebook_cells_import_draw_top_down_map():
    """
    Every code cell of Basic_MetaDrive_Usages.ipynb that calls draw_top_down_map must import it itself, so that
    the cell can be run on its own.
    """
    with open(os.path.join(examples_dir_path, "Basic_MetaDrive_Usages.ipynb"), "r") as f:
        cells = json.load(f)["cells"]
    checked = 0
    for index, cell in enumerate(cells):
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "draw_top_down_map(" in source:
            assert "import draw_top_down_map" in source, "cell {}".format(index)
            checked += 1
    assert checked > 0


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
    test_evaluate_expert_imports_names_that_exist()
    test_notebook_cells_import_draw_top_down_map()
