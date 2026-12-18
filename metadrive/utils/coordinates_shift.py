import numpy as np
from panda3d.core import Vec3
from metadrive.utils.math import Vector
from metadrive.utils.math import wrap_to_pi

#
# Now all coordinates are the same and are all in right-handed
# MetaDrive (right handed):
#                     ^ x
#                     |
#                     |
#         y<----------|
#               EgoCar/Object/Pedestrian/Cyclist and so on
#
# Panda3d (right handed):
#                     ^ x
#                     |
#                     |
#         y <---------|
#                world origin
# Note: Camera is facing to y-axis:
#                         ^ x
#                         |
#                         |
#                  | \    |
#         y <------|  |---|
#                  | /    |
#                camera origin

# Note: a model file can face the y axis. The class that loads such a model turns it by -90 degrees itself, for
# example with model.setH(-90) in metadrive/component/static_object/traffic_object.py. The functions below do not.
# MetaDrive and Panda3d use the same coordinates, so the functions below change no value. They are kept for
# compatibility.


def panda_vector(position, z=0.0) -> Vec3:
    """
    Pack a 2d or 3d position into a Vec3. The x and y values are not changed.
    If the position has two components, the height is the value of z.
    If the position has three components, its third component is the height and the argument z is ignored.
    :param position: 2d or 3d position
    :param z: the height of the position, when position is a 2d array
    :return: position represented in Vec3
    """
    if len(position) == 3:
        z = position[2]
    return Vec3(position[0], position[1], z)


def metadrive_vector(position):
    """
    Return the first two components of the position as a Vector. The values are not changed.
    :param position: Vec3, position in Panda3d
    :return: 2d position
    """
    # return np.array([position[0], -position[1]])
    # return position[0], -position[1]
    return Vector([position[0], position[1]])


def panda_heading(heading: float) -> float:
    """
    Return the heading unchanged. Kept for compatibility.
    :param heading: float, heading in any unit
    :return: the same value
    """
    # return -heading
    return heading


def metadrive_heading(heading: float) -> float:
    """
    Return the heading unchanged. Kept for compatibility.
    :param heading: float, heading in any unit
    :return: the same value
    """
    # return -heading
    return heading
