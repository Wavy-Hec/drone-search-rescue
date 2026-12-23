"""Tasks for a robot in a building: where it starts, where it has to go, and how long the way is from everywhere.

The way goes around walls and through doors, so "a metre closer" always means a metre closer on foot. A reward for the
distance as the crow flies would send the robot into the wall between it and the goal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .building import floor_corners
from .frontier import distance_field
from .standin import make_floor

__all__ = ["GoalSet", "plan_goals"]


@dataclass
class GoalSet:
    """``G`` goals, each with ``K`` places to start from. Places are x, y [m] from the corner of the block of floors."""

    goals: np.ndarray
    """``(G, 2)``"""
    starts: np.ndarray
    """``(G, K, 2)``"""
    way: np.ndarray
    """``(G, ny, nx)``: length of the shortest way to the goal from the middle of every cell of its floor [m]."""
    corners: np.ndarray
    """``(G, 2)``: the corner of the goal's floor."""


def way_to(goal: tuple[int, int], passable: np.ndarray, resolution: float) -> np.ndarray:
    """Length of the way to a goal from every cell [m]. From a cell too close to a wall it is the way from the nearest
    passable cell and the step to that one; ``inf`` in rooms from which no way leads to the goal."""
    way = distance_field(passable, goal, resolution)
    aside, (iy, ix) = distance_transform_edt(~passable, sampling=resolution, return_indices=True)
    return way[iy, ix] + aside


def plan_goals(
    seeds: list[int],
    columns: int,
    size_m: tuple[float, float] = (12.0, 12.0),
    resolution: float = 0.1,
    *,
    per_floor: int = 16,
    starts: int = 64,
    clearance_m: float = 0.55,
    room_m: float = 0.75,
    way_m: tuple[float, float] = (2.0, 8.0),
    seed: int = 0,
) -> GoalSet:
    """Draw goals and starts on the floors ``seeds``, arranged as :func:`~indoor_sar.building.block_of_floors` does.

    Goals and the ways to them keep ``clearance_m`` from every wall. Starts keep ``room_m``: the robot may face anywhere
    there, and its legs reach 0.66 m from its middle. The way from a start to its goal is ``way_m`` long.
    """
    rng = np.random.default_rng(seed)
    corners = floor_corners(len(seeds), columns, size_m)
    out_goals, out_starts, out_way, out_corners = [], [], [], []
    for floor_seed, corner in zip(seeds, corners, strict=True):
        gap = distance_transform_edt(~make_floor(floor_seed, size_m, resolution)[0], sampling=resolution)
        passable, roomy = gap > clearance_m, np.argwhere(gap > room_m)
        found = 0
        for goal in rng.permutation(np.argwhere(passable)):
            way = way_to(tuple(goal), passable, resolution)
            length = way[tuple(roomy.T)]
            near = roomy[(length >= way_m[0]) & (length <= way_m[1])]
            if len(near) < 100:  # less than a square metre to start from: the goal is in a closet
                continue
            out_goals.append(corner + (goal[::-1] + 0.5) * resolution)
            out_starts.append(corner + (near[rng.integers(len(near), size=starts), ::-1] + 0.5) * resolution)
            out_way.append(way.astype(np.float32))
            out_corners.append(corner)
            found += 1
            if found == per_floor:
                break
    return GoalSet(np.array(out_goals), np.array(out_starts), np.array(out_way), np.array(out_corners))
