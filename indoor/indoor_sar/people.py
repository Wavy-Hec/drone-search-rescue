"""People on a floor plan, who lie or sit there, and what a camera sees of them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

# length, width and height [m] of the posed people of the outdoor site, see sim/src/drone_lab/sar/people_poses.json
SIZES = {"lying": (1.65, 0.65, 0.36), "sitting": (1.10, 0.40, 0.88)}
NUMBER = (3, 6)  # on a floor
LYING = 2 / 3  # of them
TOGETHER = 0.25  # so many are beside somebody else
GAP = (0.2, 0.5)  # and so far apart [m]
AWAY_FROM_START = 1.8  # [m]


@dataclass(frozen=True)
class Body:
    x: float  # the middle [m]
    y: float
    yaw: float  # where the head is, or for somebody who sits, where the feet are [rad]
    pose: str  # a key of SIZES

    def points(self, step: float) -> np.ndarray:
        """Points all over it, ``(N, 2)``, its corners included, and not more than ``step`` [m] apart."""
        length, width, _ = SIZES[self.pose]
        x, y = (np.linspace(-d / 2, d / 2, math.ceil(d / step) + 1) for d in (length, width))
        return self._on_floor(*(a.ravel() for a in np.meshgrid(x, y)))

    def away(self, points: np.ndarray) -> np.ndarray:
        """How far points ``(N, 2)`` are from it [m], along or across, whichever is more. Below 0 they are on it."""
        length, width, _ = SIZES[self.pose]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        along, across = ((points - (self.x, self.y)) @ np.array([[c, -s], [s, c]])).T
        return np.maximum(abs(along) - length / 2, abs(across) - width / 2)

    def outline(self) -> np.ndarray:
        """Points around it, for a picture: a box with round corners."""
        length, width, _ = SIZES[self.pose]
        angle = np.linspace(0.0, 2 * math.pi, 40, endpoint=False)
        c, s = np.cos(angle), np.sin(angle)
        return self._on_floor(length / 2 * np.sign(c) * abs(c) ** 0.5, width / 2 * np.sign(s) * abs(s) ** 0.5)

    def _on_floor(self, along: np.ndarray, across: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.x + c * along - s * across, self.y + s * along + c * across], axis=1)


class Sighting(NamedTuple):
    """What a detector has taken for a person in one picture."""

    score: float  # how sure it is, from 0 to 1
    points: np.ndarray  # of the person, ``(N, 2)``: where they are on the floor, as the robot sees them [m]


class Shot(NamedTuple):
    """All that one picture shows."""

    people: list[Sighting]
    obstacles: (
        np.ndarray
    )  # points of everything that lies on the floor, ``(N, 2)``, whether the detector knows it or not


def place_people(
    seed: int, occupied: np.ndarray, start: tuple[int, int], number: int | None = None, resolution: float = 0.1
) -> list[Body]:
    """Random people on a floor of :func:`~indoor_sar.standin.make_floor`, fewer than ``number`` if there is no room."""
    rng = np.random.default_rng([seed, 1])  # not the numbers the floor was drawn with
    if number is None:
        number = int(rng.integers(NUMBER[0], NUMBER[1] + 1))
    size = np.array(occupied.shape[::-1]) * resolution
    at_start = (np.array(start[::-1]) + 0.5) * resolution
    people: list[Body] = []
    for _ in range(1000 * number):
        if len(people) == number:
            break
        pose = "lying" if rng.random() < LYING else "sitting"
        yaw = rng.uniform(-math.pi, math.pi)
        if people and rng.random() < TOGETHER:  # beside somebody, about parallel
            other = people[rng.integers(len(people))]
            yaw = other.yaw + rng.normal(0.0, 0.3)
            beside = (SIZES[pose][1] + SIZES[other.pose][1]) / 2 + rng.uniform(*GAP)
            side = other.yaw + rng.choice([-1, 1]) * math.pi / 2
            x, y = other.x + beside * math.cos(side), other.y + beside * math.sin(side)
        else:
            x, y = rng.uniform(0.0, size)
        body = Body(float(x), float(y), float(yaw), pose)
        points = body.points(0.05)
        if (points <= 0.0).any() or (points >= size).any() or math.dist((x, y), at_start) < AWAY_FROM_START:
            continue
        cells = np.floor(points / resolution).astype(int)
        if occupied[cells[:, 1], cells[:, 0]].any():
            continue
        if all(np.linalg.norm(points[:, None] - p.points(0.1), axis=2).min() > GAP[0] / 2 for p in people):
            people.append(body)
    return people


def count_found(places: np.ndarray, people: list[Body]) -> int:
    """How many people are at one of these ``places`` ``(N, 2)``, up to 0.8 m from it. A place counts for one person."""
    left, found = list(places), 0
    for person in people:
        off = [math.dist(place, (person.x, person.y)) for place in left]
        if off and min(off) < 0.8:
            left.pop(int(np.argmin(off)))
            found += 1
    return found


def read_people(path: Path) -> list[Body]:
    """What :func:`write_people` has written."""
    rows = [[float(word) for word in line.split()] for line in path.read_text().splitlines()]
    poses = {size: pose for pose, size in SIZES.items()}
    return [Body(x, y, math.radians(degrees), poses[tuple(size)]) for x, y, degrees, *size in rows]


def write_people(path: Path, people: list[Body]) -> None:
    """For ``explore_floor`` and its simulated camera: a line ``x y degrees length width height`` for everybody."""
    lines = []
    for p in people:
        length, width, height = SIZES[p.pose]
        lines.append(f"{p.x:.3f} {p.y:.3f} {math.degrees(p.yaw):.2f} {length} {width} {height}\n")
    path.write_text("".join(lines))
