"""A real camera for the walking robot: from a picture with depth, and the boxes of a detector, to a :class:`Shot`.

The picture is that of a depth camera like the Intel RealSense D455. The depth of a pixel is measured along the axis of
the camera, not along the ray. Isaac Lab calls that ``distance_to_image_plane``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .people import Shot, Sighting

WIDTH, HEIGHT = 848, 480  # of a picture [px]
WIDE = math.radians(87.0)  # the angle it shows, from left to right
FOCAL_LENGTH = WIDTH / 2 / math.tan(WIDE / 2)  # [px]
# Where the camera is: ahead of the middle of the robot, to its left, and up [m]. The pilot needs to know the first:
# --camera-ahead.
EYE = np.array([0.54, 0.0, 0.55])
TILT = math.radians(15.0)  # how far down it looks

PERSON_HEIGHTS = (0.05, 1.3)  # points of people who lie or sit are so high above the floor [m]
OBSTACLE_HEIGHTS = (0.08, 0.6)  # points of what the robot must not walk into are so high above the floor [m]
OBSTACLE_RANGE = 3.0  # farther away the depth is not good enough for obstacles [m]
MIN_POINTS = 8  # a person has at least so many
GAP = 0.3  # what is farther behind the rest than this is something else [m]
REACH = 1.15  # nobody reaches farther than this from their middle [m]
CELL = 0.05  # one point is enough for a square of this size on the floor [m]

SCRIPT = Path(__file__).resolve().parents[2] / "gcs" / "scripts" / "find_people.py"


def shot(depth: np.ndarray, boxes: Iterable[Sequence[float]]) -> Shot:
    """What a picture shows. ``depth`` is ``(HEIGHT, WIDTH)`` [m], and the ``boxes`` are from :meth:`Detector.find`."""
    points = points_of(depth)
    people = [Sighting(box[4], person) for box in boxes if (person := _person_in(points, box)) is not None]
    obstacles = _between(points[::2, ::2], OBSTACLE_HEIGHTS)
    return Shot(people, _thin(obstacles[_distance(obstacles) < OBSTACLE_RANGE]))


def points_of(depth: np.ndarray) -> np.ndarray:
    """Where every second pixel is, in both directions: ahead of the robot, to its left, and up [m]. nan if unknown."""
    v, u = np.mgrid[0:HEIGHT:2, 0:WIDTH:2] + 0.5
    along = depth[::2, ::2].astype(float)
    along = np.where(np.isfinite(along) & (along > 0.05), along, np.nan)
    right, below = (u - WIDTH / 2) / FOCAL_LENGTH * along, (v - HEIGHT / 2) / FOCAL_LENGTH * along
    c, s = math.cos(TILT), math.sin(TILT)
    return np.stack([c * along - s * below, -right, -s * along - c * below], axis=-1) + EYE


def _between(points: np.ndarray, heights: tuple[float, float]) -> np.ndarray:
    """Where the points between two heights are on the floor."""
    points = points.reshape(-1, 3)
    return points[(points[:, 2] > heights[0]) & (points[:, 2] < heights[1])][:, :2]


def _distance(points: np.ndarray) -> np.ndarray:
    """How far points on the floor are from the camera [m]."""
    return np.linalg.norm(points - EYE[:2], axis=1)


def _person_in(points: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    """Points of the person in a box, on the floor, or None if it shows too few.

    The box also shows what is behind them, and maybe a pole in front of them. So the person is the nearest group of
    points with at least a quarter of all, or the largest group if none has that many.
    """
    x1, y1, x2, y2 = (max(0, round(v / 2)) for v in box[:4])
    body = _between(points[y1:y2, x1:x2], PERSON_HEIGHTS)
    if len(body) < MIN_POINTS:
        return None
    body = body[np.argsort(_distance(body))]
    groups = np.split(body, np.flatnonzero(np.diff(_distance(body)) > GAP) + 1)
    person = next((group for group in groups if len(group) >= len(body) / 4), max(groups, key=len))
    return _thin(person[np.linalg.norm(person - np.median(person, axis=0), axis=1) <= REACH])


def _thin(points: np.ndarray) -> np.ndarray:
    cells = np.floor(points / CELL).astype(int)
    return points[np.unique(cells, axis=0, return_index=True)[1]]


class Detector:
    """YOLO in a program of its own, ``gcs/scripts/find_people.py``, which says why it is one.

    ``python`` is that of an environment with Ultralytics, and ``options`` are those of the script. When this returns,
    the detector has seen a first picture: a mistake should show before the robot walks.
    """

    def __init__(self, python: str | Path, *options: str):
        # these lead to the packages of Isaac Lab
        not_for_it = ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD")
        self.process = subprocess.Popen(
            [python, SCRIPT, *options, "--size", str(WIDTH), str(HEIGHT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={name: value for name, value in os.environ.items() if name not in not_for_it},
            start_new_session=True,  # Ctrl+C is not for the program: whoever has started it closes it
        )
        self.find(np.zeros((HEIGHT, WIDTH, 3), np.uint8))

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def find(self, picture: np.ndarray) -> list[list[float]]:
        """The boxes ``x1, y1, x2, y2`` [px] around people in an RGB picture, each with a score from 0 to 1."""
        if picture.shape != (HEIGHT, WIDTH, 3) or picture.dtype != np.uint8:
            raise ValueError(f"a picture has {HEIGHT} x {WIDTH} x 3 bytes, not {picture.shape} of {picture.dtype}")
        with contextlib.suppress(BrokenPipeError):  # then there is no answer either
            self.process.stdin.write(np.ascontiguousarray(picture).data)
            self.process.stdin.flush()
        answer = self.process.stdout.readline()
        if not answer:
            raise RuntimeError(f"the detector has ended, see what {SCRIPT.name} has printed above")
        return json.loads(answer)

    def close(self) -> None:
        self.process.communicate(timeout=10)  # also takes an answer that nobody has read
