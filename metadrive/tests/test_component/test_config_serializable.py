"""Test of Config.get_serializable_dict."""
import json

import numpy as np

from metadrive.utils import Config


def test_serializable_dict_converts_nested_arrays():
    """
    get_serializable_dict turns NumPy arrays into lists at every depth, so the result can be written as JSON.
    get_dict keeps the arrays.
    """
    config = Config(
        {
            "top": np.array([1, 2]),
            "nested": {
                "array": np.array([3.5, 4.5]),
                "deeper": {
                    "array": np.array([5, 6])
                }
            }
        }
    )
    config.update({"plain_dict": {"array": np.array([6, 7])}})

    serializable = config.get_serializable_dict()
    assert serializable == {
        "top": [1, 2],
        "nested": {
            "array": [3.5, 4.5],
            "deeper": {
                "array": [5, 6]
            }
        },
        "plain_dict": {
            "array": [6, 7]
        }
    }
    assert json.loads(json.dumps(serializable)) == serializable

    plain = config.get_dict()
    assert isinstance(plain["top"], np.ndarray)
    assert isinstance(plain["nested"]["array"], np.ndarray)
    assert isinstance(plain["nested"]["deeper"]["array"], np.ndarray)
    assert type(plain["nested"]) is dict and type(plain["nested"]["deeper"]) is dict


if __name__ == '__main__':
    test_serializable_dict_converts_nested_arrays()
