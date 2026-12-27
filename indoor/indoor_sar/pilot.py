"""The C++ pilot of ``explorer/`` as a process: what a robot measures goes in, what it has to do comes out."""

from __future__ import annotations

import contextlib
import itertools
import math
import subprocess
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .people import Shot, Sighting

PROGRAM = Path(__file__).resolve().parents[1] / "explorer" / "build" / "pilot"
MAP_CELL = 0.05  # of the SLAM [m]
UNSEEN = 205  # a pixel of a map where nothing has been seen. Walls are darker, free floor is brighter


class Answer(NamedTuple):
    speed: np.ndarray  # how fast to go forwards and to the left [m/s], and to turn to the left [rad/s]
    finished: bool  # nothing is left that the robot can get to, and it is back at the start
    given_up: int  # so many places it did not get to, although its map shows a way there
    pose: np.ndarray  # where the SLAM sees the robot: x, y [m], yaw [rad]
    people: int  # so many it has found


class Program:
    """A C++ program of ``explorer/`` as a process: lines go in, and lines come out."""

    def __init__(self, program: Path, *options: str):
        if not program.is_file():
            raise FileNotFoundError(f"{program} is missing: scripts/check.sh lidar_slam explorer builds it")
        pipe = subprocess.PIPE
        self.process = subprocess.Popen(
            [program, *options],
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
            text=True,
            start_new_session=True,  # Ctrl+C is not for the program: the pilot has to write its last picture
        )

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # When the program has ended, writing fails. That is not worth an error here: numbers() says why it has.

    def write(self, text: str) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.write(text)

    def flush(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.flush()

    def numbers(self) -> np.ndarray:
        """The next line of its answer."""
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.process.args[0].name} has ended: {self.process.stderr.read().strip()}")
        return np.array(line.split(), dtype=float)

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()
        self.process.wait(timeout=10)


class Pilot(Program):
    """Give it to a :class:`~indoor_sar.lidar_log.DriveLog` as ``reader``, and ask for an answer after every scan.

    ``options`` are those of ``pilot``, see ``explorer/src/pilot_main.cpp``.
    """

    def __init__(self, *options: str, program: Path = PROGRAM):
        super().__init__(program, *options)

    def answer(self) -> Answer:
        numbers = self.numbers()
        return Answer(numbers[:3], bool(numbers[3]), int(numbers[4]), numbers[5:8], int(numbers[8]))


class SimulatedCamera(Program):
    """A camera on the robot, whose detector finds most of the people of a floor, see ``explorer/src``."""

    def __init__(self, floor: Path, people: Path, seed: int):
        super().__init__(PROGRAM.with_name("simulated_camera"), str(floor), str(people), "--seed", str(seed))

    def look(self, pose: np.ndarray) -> Shot:
        """A picture taken with the robot at ``x, y, yaw`` on the floor plan."""
        self.write("{:.4f} {:.4f} {:.5f}\n".format(*pose))
        self.flush()
        rows = [self.numbers() for _ in range(int(self.numbers()[0]))]
        people = [Sighting(row[0], row[1:].reshape(-1, 2)) for row in rows]
        return Shot(people, self.numbers().reshape(-1, 2))


def read_map(path: Path) -> np.ndarray:
    """The pixels of a floor plan or of a map, a grey image in the format PGM. Its first row is at the top."""
    with open(path, "rb") as file:
        file.readline()
        width, height = map(int, file.readline().split())
        file.readline()
        return np.frombuffer(file.read(), np.uint8).reshape(height, width)


def read_moment(path: Path) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    """What the pilot wrote for a film at one moment, ``path`` with .pgm and with .txt, see ``explorer/src/film.hpp``.

    Returns the image of the map, and the points ``(N, 2)`` of every line of the text [m] by what they are.
    """
    points: dict[str, list[np.ndarray]] = {}
    for line in path.with_suffix(".txt").read_text().splitlines():
        what, *numbers = line.split()
        points.setdefault(what, []).append(np.array(numbers, dtype=float).reshape(-1, 2))
    return read_map(path.with_suffix(".pgm")), points


def to_floor(start: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Where points ``(..., 2)`` are on the floor plan that a robot sees from its start, a pose x, y [m], yaw [rad]."""
    c, s = math.cos(start[2]), math.sin(start[2])
    return points @ np.array([[c, s], [-s, c]]) + start[:2]


def from_start(start: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The other way round: x is how far ahead of its start they are, and y how far to the left."""
    c, s = math.cos(start[2]), math.sin(start[2])
    return (points - start[:2]) @ np.array([[c, -s], [s, c]])


def start_of(film: Path) -> np.ndarray:
    """Where a robot began on the floor plan. Everything in its film is seen from there."""
    path = film / "start.pose"
    return np.loadtxt(path).reshape(3) if path.is_file() else np.zeros(3)


def area_seen(film: Path, occupied: np.ndarray, resolution: float, narrow: float) -> tuple[float, float]:
    """How much of a floor is on the last map in the folder ``film``, and how much there is to see [m^2].

    That is what a robot can get to from its start, keeping ``narrow`` [m] away from walls. A cell of the floor plan has
    been seen when a part of it is free on the map, whose cells are smaller. The camera need not have searched it yet.
    """
    from scipy.ndimage import distance_transform_edt  # here, because draw_exploration.py can do without SciPy

    from .frontier import distance_field

    start = start_of(film)
    passable = distance_transform_edt(~occupied, sampling=resolution) > narrow
    begin = tuple(int(v / resolution) for v in start[1::-1])  # a cell is (iy, ix)
    there = np.argwhere(np.isfinite(distance_field(passable, begin, resolution)))[:, ::-1]
    image, points = read_moment(max(film.glob("*.txt")))
    known = np.pad(image[::-1] > UNSEEN, 1)  # an image begins at the top; the padding is for places beside the map
    seen = np.zeros(len(there), dtype=bool)
    for part in itertools.product((0.25, 0.75), repeat=2):
        xy = from_start(start, (there + part) * resolution)
        cell = np.floor((xy - points["corner"][0][0]) / MAP_CELL).astype(int) + 1
        x, y = np.clip(cell, 0, np.array(known.shape[::-1]) - 1).T
        seen |= known[y, x]
    return float(seen.sum() * resolution**2), len(seen) * resolution**2


class SpeedControl:
    """Makes walking robots go as fast as they are told.

    A walking policy ignores small speeds: told to go back at 0.05 m/s, it stands. This adds up how far each robot has
    fallen behind, and asks for more until it moves. So it goes in steps then, but at the wanted speed on average. It
    also brings a robot back that drifts to the side.
    """

    GAIN = 3.0  # so much faster for being a metre behind [1/s]
    MOST = np.array([0.15, 0.15, 0.25])  # more does not count [m, m, rad]: a robot that was held must not run off
    LIMIT = 1.0  # the walking policies were not trained for more [m/s, rad/s]

    def __init__(self, robots: int, dt: float):
        self.dt = dt
        self.behind = np.zeros((robots, 3))  # [m, m, rad]

    def __call__(self, wanted: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """What to tell the robots. All arrays are ``(robots, 3)``, with speeds as in :class:`Answer`."""
        self.behind = np.clip(self.behind + self.dt * (wanted - measured), -self.MOST, self.MOST)
        told = np.clip(wanted + self.GAIN * self.behind, -self.LIMIT, self.LIMIT)
        return np.where((wanted == 0.0).all(axis=1, keepdims=True), 0.0, told)  # to stand is to stand
