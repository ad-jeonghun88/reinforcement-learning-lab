"""
Game package containing Race Track and Car physics with Lidar sensors.
"""

from game.track import Track, Point, Segment, make_grand_prix_track, make_oval_speedway
from game.car import (
    Car,
    ACTION_STEER_LEFT,
    ACTION_STEER_RIGHT,
    ACTION_GAS,
    ACTION_BRAKE,
    ACTION_COAST,
    NUM_ACTIONS,
    ACTION_NAMES,
    LIDAR_ANGLES_DEG,
    LIDAR_MAX_RANGE,
)

__all__ = [
    "Track",
    "Point",
    "Segment",
    "make_grand_prix_track",
    "make_oval_speedway",
    "Car",
    "ACTION_STEER_LEFT",
    "ACTION_STEER_RIGHT",
    "ACTION_GAS",
    "ACTION_BRAKE",
    "ACTION_COAST",
    "NUM_ACTIONS",
    "ACTION_NAMES",
    "LIDAR_ANGLES_DEG",
    "LIDAR_MAX_RANGE",
]
