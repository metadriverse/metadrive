"""Test of get_source with start and end markers."""
import pytest


def test_get_source_missing_marker():
    """get_source raises ValueError when a start or end marker is not in the source code."""
    from metadrive.utils.doc_utils import get_source
    from metadrive.utils.math import wrap_to_pi

    assert get_source(wrap_to_pi, ("def", ":")).startswith("def wrap_to_pi(")
    with pytest.raises(ValueError, match="no such end marker"):
        get_source(wrap_to_pi, ("def", "no such end marker"))
    with pytest.raises(ValueError, match="no such start marker"):
        get_source(wrap_to_pi, ("no such start marker", ":"))


if __name__ == '__main__':
    test_get_source_missing_marker()
