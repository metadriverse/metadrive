import numpy as np
import pytest


def test_utils():
    from metadrive.utils.math import safe_clip, safe_clip_for_small_array, get_vertical_vector, distance_greater

    arr = np.array([np.nan, np.inf, -np.inf, 1000000000000000000000000000, -10000000000000000, 0, 1])
    ans = np.array([0, 1, -1, 1, -1, 0, 1])
    assert np.array_equal(safe_clip(arr, -1, 1), ans)
    assert np.array_equal(safe_clip_for_small_array(arr, -1, 1), ans)

    assert np.dot(get_vertical_vector([0, 1])[0], [0, 1]) == 0
    assert np.dot(get_vertical_vector([0, 1])[1], [0, 1]) == 0

    for _ in range(20):
        pos = np.random.normal(0, 1, size=(2, ))
        assert distance_greater(pos, (0, 0), 0.5) == (abs(np.linalg.norm(pos, ord=2)) > 0.5)


def test_get_np_random_seed():
    """NumPy integer seeds work like int seeds, and invalid seeds raise a clear error."""
    from metadrive.utils.random_utils import get_np_random, create_seed, _int_list_from_bigint

    expected = get_np_random(5).randint(1 << 30, size=3)
    for seed in (np.int64(5), np.uint32(5)):
        assert np.array_equal(get_np_random(seed).randint(1 << 30, size=3), expected)

    for seed in (-1, 2.5, "abc"):
        with pytest.raises(ValueError, match="Seed must be a non-negative integer"):
            get_np_random(seed)
    with pytest.raises(TypeError, match="Invalid type for seed"):
        create_seed(2.5)
    with pytest.raises(ValueError, match="Seed must be non-negative"):
        _int_list_from_bigint(-1)


def test_create_seed_numpy_integer():
    """create_seed accepts a NumPy integer and returns the same seed as for the equal int."""
    from metadrive.utils.random_utils import create_seed

    for seed in (np.int64(5), np.uint32(5)):
        assert create_seed(seed) == create_seed(5)


def test_registry_has_first_block_and_plain_intersections():
    """get_metadrive_class finds FirstPGBlock, InterSection, InterSectionWithUTurn and TInterSection by class name."""
    from metadrive.component.pgblock.first_block import FirstPGBlock
    from metadrive.component.pgblock.intersection import InterSection, InterSectionWithUTurn
    from metadrive.component.pgblock.t_intersection import TInterSection
    from metadrive.component.pgblock.straight import Straight
    from metadrive.utils.registry import get_metadrive_class

    for block in (FirstPGBlock, InterSection, InterSectionWithUTurn, TInterSection, Straight):
        assert get_metadrive_class(block.__name__) is block


if __name__ == '__main__':
    test_utils()
    test_get_np_random_seed()
    test_create_seed_numpy_integer()
    test_registry_has_first_block_and_plain_intersections()
