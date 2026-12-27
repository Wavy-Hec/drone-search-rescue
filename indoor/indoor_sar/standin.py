"""A 2-D simulator to test the exploration without Isaac Sim, ROS 2 or a SLAM: random floors, a laser, a robot.

The robot knows its cell exactly and the sensor makes no mistakes, so this checks the exploration alone.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .frontier import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    Explorer,
    FrontierCfg,
    classify,
    distance_field,
    nearest_cell,
    traversable_mask,
)

# a floor, lengths in metres
MIN_ROOM = 3.5
DOOR = 1.2
WALL = 0.2
RUBBLE_PILES = 14
RUBBLE_RADIUS = (0.2, 0.7)
START_CLEARANCE = 1.5  # no rubble this close to the start

# an exploration
SENSOR_RANGE = 6.0  # [m]
REPLAN_CELLS = 5  # drive this far, then choose again
MAX_DECISIONS = 5000


def make_floor(
    seed: int, size_m: tuple[float, float] = (24.0, 16.0), resolution: float = 0.1
) -> tuple[np.ndarray, tuple[int, int]]:
    """A random floor of a damaged building: rooms with a door in every wall between them, and piles of rubble.

    Rubble may land in a doorway and close a room off. Returns the ``(ny, nx)`` mask of walls and rubble, and the cell
    ``(iy, ix)`` where the robot starts, 1 m inside the lower-left corner.
    """
    rng = np.random.default_rng(seed)
    nx, ny = round(size_m[0] / resolution), round(size_m[1] / resolution)
    wall = max(1, round(WALL / resolution))
    door = max(1, round(DOOR / resolution))
    room = max(1, round(MIN_ROOM / resolution))
    occupied = np.zeros((ny, nx), dtype=bool)
    occupied[:wall, :] = occupied[-wall:, :] = occupied[:, :wall] = occupied[:, -wall:] = True
    doorways = np.zeros((ny, nx), dtype=bool)  # no wall is built here, so that a new wall never closes a door

    def split(y0: int, y1: int, x0: int, x1: int) -> None:
        """Cut the room ``[y0, y1) x [x0, x1)`` in two with a wall across its longer side, then cut the halves."""
        h, w = y1 - y0, x1 - x0
        can_cut_x = w >= 2 * room + wall
        can_cut_y = h >= 2 * room + wall
        if not (can_cut_x or can_cut_y):
            return
        if can_cut_x and (w >= h or not can_cut_y):
            x = int(rng.integers(x0 + room, x1 - room - wall + 1))  # the wall is columns [x, x + wall)
            d = int(rng.integers(y0, y1 - door + 1))  # the door is rows [d, d + door)
            doorways[d : d + door, x - door : x + wall + door] = True
            occupied[y0:y1, x : x + wall] |= ~doorways[y0:y1, x : x + wall]
            split(y0, y1, x0, x)
            split(y0, y1, x + wall, x1)
        else:
            y = int(rng.integers(y0 + room, y1 - room - wall + 1))
            d = int(rng.integers(x0, x1 - door + 1))
            doorways[y - door : y + wall + door, d : d + door] = True
            occupied[y : y + wall, x0:x1] |= ~doorways[y : y + wall, x0:x1]
            split(y0, y, x0, x1)
            split(y + wall, y1, x0, x1)

    split(wall, ny - wall, wall, nx - wall)

    start = (wall + round(1.0 / resolution), wall + round(1.0 / resolution))
    yy, xx = np.mgrid[0:ny, 0:nx]
    for _ in range(RUBBLE_PILES):
        cy, cx = rng.uniform(wall, ny - wall), rng.uniform(wall, nx - wall)
        radius = rng.uniform(*RUBBLE_RADIUS) / resolution
        if math.hypot(cy - start[0], cx - start[1]) < radius + START_CLEARANCE / resolution:
            continue
        occupied |= (yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2 <= radius**2
    return occupied, start


def write_floor(path: Path, occupied: np.ndarray) -> None:
    """A floor as a grey image in the format PGM, a pixel for every cell: walls and rubble are black."""
    pixels = np.where(occupied[::-1], 0, 254).astype(np.uint8)  # an image begins at the top
    path.write_bytes(b"P5\n%d %d\n255\n" % pixels.shape[::-1] + pixels.tobytes())


def sense(occupied: np.ndarray, known: np.ndarray, cell: tuple[int, int], range_cells: float) -> None:
    """Draw on the map ``known`` what a range sensor in the middle of ``cell`` sees of the floor ``occupied``.

    Each of its 720 rays is walked in steps of half a cell. The cells before the first occupied one become FREE, that
    one becomes OCCUPIED, and what lies behind it stays as it is.
    """
    ny, nx = occupied.shape
    angles = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    steps = np.arange(0.0, range_cells + 0.5, 0.5)
    iy = np.floor(cell[0] + 0.5 + np.outer(np.sin(angles), steps)).astype(int)
    ix = np.floor(cell[1] + 0.5 + np.outer(np.cos(angles), steps)).astype(int)
    inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
    hit = np.zeros(inside.shape, dtype=bool)
    hit[inside] = occupied[iy[inside], ix[inside]]
    blocked = hit | ~inside
    blocked_so_far = np.cumsum(blocked, axis=1)
    crossed = blocked_so_far == 0
    wall = hit & (blocked_so_far == 1)
    known[iy[crossed], ix[crossed]] = FREE
    known[iy[wall], ix[wall]] = OCCUPIED


def cast(occupied: np.ndarray, resolution: float, xy: np.ndarray, angles: np.ndarray, max_range: float) -> np.ndarray:
    """What a perfect laser at ``xy`` measures along each of the ``angles`` [m], ``inf`` beyond ``max_range``.

    ``xy`` is one place ``(2,)``, or one for every ray ``(2, N)``. Every ray walks from cell border to cell border
    (Amanatides and Woo, 1987), all rays in step.
    """
    ny, nx = occupied.shape
    direction = np.stack([np.cos(angles), np.sin(angles)])
    direction[np.abs(direction) < 1e-12] = 1e-12
    start = np.broadcast_to(np.asarray(xy, dtype=float).reshape(2, -1) / resolution, (2, len(angles)))
    cell = np.floor(start).astype(int)
    step = np.sign(direction).astype(int)
    border = (cell + (step > 0) - start) / direction  # distance to the next border in x and in y, in cells
    per_cell = 1.0 / np.abs(direction)
    out = np.full(len(angles), np.inf)
    active = np.arange(len(angles))
    while len(active):
        axis = np.argmin(border[:, active], axis=0)
        distance = border[axis, active]
        cell[axis, active] += step[axis, active]
        border[axis, active] += per_cell[axis, active]
        ix, iy = cell[0, active], cell[1, active]
        inside = (distance * resolution <= max_range) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        hit = inside.copy()
        hit[inside] = occupied[iy[inside], ix[inside]]
        out[active[hit]] = distance[hit] * resolution
        active = active[inside & ~hit]
    return out


@dataclass
class ExplorationRun:
    """What :func:`explore` did."""

    known: np.ndarray  # the robot's map at the end
    trail: np.ndarray  # every cell the robot was on, in order, (N, 2)
    length_m: float = 0.0  # distance driven
    decisions: int = 0  # how often a frontier was picked
    finished: bool = False  # no frontier was left; False when it ran out of decisions
    switches: int = 0  # how often it left a frontier that was still there for a better one
    snaps: int = 0  # how often it stood too close to an obstacle it had just seen, and was moved off
    gave_up: list[tuple[int, int]] = field(default_factory=list)  # goals the A* found no path to; none are expected


def explore(
    occupied: np.ndarray,
    start: tuple[int, int],
    resolution: float,
    cfg: FrontierCfg | None = None,
    *,
    room_m: float = 0.0,
) -> ExplorationRun:
    """Explore the floor ``occupied`` until no frontier is left.

    The robot asks the :class:`Explorer` for a frontier, plans to it with A* on its own map, drives a few cells while
    looking around after each, and asks again. With ``room_m`` it keeps that far from walls where it can, instead of
    taking the shortest way.
    """
    from drone_lab.teaming.planner import astar  # here, so that the training task does without drone_lab

    cfg = cfg or FrontierCfg()
    known = np.full(occupied.shape, UNKNOWN, dtype=np.int8)
    trail: list[tuple[int, int]] = []
    explorer = Explorer(cfg)
    run = ExplorationRun(known, trail=np.zeros((0, 2), dtype=int))

    def go_to(cell: tuple[int, int]) -> None:
        trail.append(cell)
        sense(occupied, known, cell, SENSOR_RANGE / resolution)

    def traversable() -> np.ndarray:
        free, occupied_known, _ = classify(known, cfg)
        return traversable_mask(free, occupied_known, cfg.robot_radius_m / resolution)

    go_to((int(start[0]), int(start[1])))
    for _ in range(MAX_DECISIONS):
        robot = trail[-1]
        target = explorer.update(known, robot, resolution)
        if target is None:
            run.finished = True
            break
        run.decisions += 1

        mask = traversable()
        at = nearest_cell(mask, robot, cfg.max_start_snap_m / resolution)
        cost = np.where(mask, _cost_per_metre(known, cfg, resolution, room_m), np.inf)
        path, _, _ = astar(cost, at, target.goal, resolution=resolution)
        if len(path) == 0:
            run.gave_up.append(target.goal)
            explorer.give_up()
            continue
        if at != robot:
            run.snaps += 1
            go_to(at)
        for cell in path[1 : 1 + REPLAN_CELLS]:
            cell = (int(cell[0]), int(cell[1]))
            if not traversable()[cell]:
                break  # what it has just seen is too close to the way
            go_to(cell)

    for a, b in itertools.pairwise(trail):
        run.length_m += math.dist(a, b) * resolution
    run.trail = np.asarray(trail, dtype=int)
    run.switches = explorer.switches
    return run


def _cost_per_metre(known: np.ndarray, cfg: FrontierCfg, resolution: float, room_m: float) -> np.ndarray | float:
    """1, rising to 4 closer than ``room_m`` to a wall, so that the way keeps to the middle of rooms and doors."""
    if room_m <= cfg.robot_radius_m:
        return 1.0
    clear = distance_transform_edt(known < cfg.occupied_min) * resolution
    return 1.0 + 3.0 * np.clip((room_m - clear) / (room_m - cfg.robot_radius_m), 0.0, 1.0)


def exploration_path(
    occupied: np.ndarray, start: tuple[int, int], resolution: float, cfg: FrontierCfg | None = None, room_m: float = 0.0
) -> np.ndarray:
    """The way :func:`explore` takes as points ``(N, 2)``: x, y [m] from the corner of the floor, with rounded turns."""
    trail = explore(occupied, start, resolution, cfg, room_m=room_m).trail
    path = (trail[:, ::-1] + 0.5) * resolution
    kernel = np.ones(5) / 5
    padded = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)])


def legs(path: np.ndarray) -> list[np.ndarray]:
    """Cut a way into pieces where it turns back on itself, as at a dead end, and drop pieces under half a metre.

    A robot that steers for a point ahead of it on the way needs that point to be ahead, not under its feet.
    """
    reach = 5  # points
    before, after = path[reach:-reach] - path[: -2 * reach], path[2 * reach :] - path[reach:-reach]
    back = (before * after).sum(axis=1) < 0.0  # turns by more than 90 degrees within `reach` points
    edges = np.flatnonzero(np.diff(np.concatenate([[False], back, [False]]).astype(int)))
    cuts = [reach + (first + end) // 2 for first, end in edges.reshape(-1, 2)]
    pieces = np.split(path, cuts)
    return [p for p in pieces if len(p) > 1 and np.hypot(*np.diff(p, axis=0).T).sum() >= 0.5]


def coverage(
    occupied: np.ndarray, known: np.ndarray, start: tuple[int, int], resolution: float, cfg: FrontierCfg | None = None
) -> dict:
    """Compare the robot's map ``known`` with the true floor.

    ``reachable_cells`` counts the cells the robot could get to from ``start`` if it knew the whole floor, and
    ``coverage`` is the share of them that its map shows as free. ``wrong_cells`` counts those that are free on the map
    and occupied in truth, or the other way round.
    """
    cfg = cfg or FrontierCfg()
    reachable = np.isfinite(
        distance_field(traversable_mask(~occupied, occupied, cfg.robot_radius_m / resolution), start)
    )
    free, occupied_known, _ = classify(known, cfg)
    return {
        "reachable_cells": int(reachable.sum()),
        "coverage": float((free & reachable).sum() / max(int(reachable.sum()), 1)),
        "wrong_cells": int((free & occupied).sum() + (occupied_known & ~occupied).sum()),
    }
