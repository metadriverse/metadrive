"""Test of generate_gif with pygame surfaces."""
import numpy as np


def test_generate_gif_from_pygame_surface(tmp_path):
    """A GIF made from pygame surfaces keeps the width and height of the surfaces."""
    import pygame
    from PIL import Image
    from metadrive.utils.doc_utils import generate_gif

    surface = pygame.Surface((100, 50))
    surface.fill((255, 0, 0), pygame.Rect(0, 0, 100, 10))
    gif_name = str(tmp_path / "surface.gif")
    generate_gif([surface, surface], gif_name=gif_name, is_pygame_surface=True)
    with Image.open(gif_name) as img:
        assert img.size == (100, 50)
        frame = np.array(img.convert("RGB"))
    assert (frame[:10] == (255, 0, 0)).all() and (frame[10:] == (0, 0, 0)).all()
