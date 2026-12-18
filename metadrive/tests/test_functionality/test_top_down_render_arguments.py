import numpy as np
import pygame

from metadrive.envs.metadrive_env import MetaDriveEnv


def _make_env():
    return MetaDriveEnv(dict(map="S", traffic_density=0, log_level=50))


def test_top_down_to_image_in_first_call():
    """to_image can be passed in the first top-down render call of an episode, which creates the renderer."""
    for to_image, expected_type in [(True, np.ndarray), (False, pygame.Surface)]:
        env = _make_env()
        try:
            env.reset(seed=0)
            frame = env.render(mode="topdown", window=False, screen_size=(200, 100), to_image=to_image)
            assert isinstance(frame, expected_type)
            if to_image:
                assert frame.shape == (100, 200, 3)
        finally:
            env.close()


class _StringWithItems(str):
    def items(self):
        return [("some", "text")]


def test_top_down_text_as_string():
    """A string given as text is drawn on the top-down frame as one line."""
    env = _make_env()
    try:
        env.reset(seed=0)
        plain = env.render(mode="topdown", window=False, screen_size=(200, 100))
        with_text = env.render(mode="topdown", window=False, screen_size=(200, 100), text="some text")
        with_dict = env.render(mode="topdown", window=False, screen_size=(200, 100), text={"some": "text"})
        with_empty_text = env.render(mode="topdown", window=False, screen_size=(200, 100), text="")
        with_items = env.render(mode="topdown", window=False, screen_size=(200, 100), text=_StringWithItems("x"))
        assert with_text.shape == plain.shape == (100, 200, 3)
        assert not np.array_equal(with_text, plain)
        assert not np.array_equal(with_dict, plain)
        assert np.array_equal(with_empty_text, plain)
        # An object that has items() is still drawn as "key:value" lines, also when it is a string.
        assert np.array_equal(with_items, with_dict)
    finally:
        env.close()


if __name__ == "__main__":
    test_top_down_to_image_in_first_call()
    test_top_down_text_as_string()
