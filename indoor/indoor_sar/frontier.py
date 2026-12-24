"""Frontier exploration on an occupancy grid: where should the robot drive next, to see more of the building?

A frontier is the border between what the map knows is free and what nobody has seen yet (Yamauchi, 1997). The grid is
that of a ``nav_msgs/OccupancyGrid``: ``(ny, nx)`` integers, -1 unknown, 0..100 the chance in percent that a cell is
occupied. A cell is ``(iy, ix)``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

UNKNOWN = -1
FREE = 0
OCCUPIED = 100

SQRT2 = math.sqrt(2.0)


@dataclass
class FrontierCfg:
    robot_radius_m: float = 0.35  # the robot's centre keeps this far from every occupied cell
    min_frontier_m: float = 0.5  # shorter frontiers are ignored: gaps the robot could not use, and noise in the map
    # Metres of extra driving that one metre of frontier is worth. 0 takes the nearest frontier, which drove the least:
    # 90 m on average on 12 floors, against 102 m with 1 and 114 m with 3.
    gain_weight: float = 0.0
    free_max: int = 25  # [%] a cell is free up to here
    occupied_min: int = 65  # [%] and occupied from here on. In between it is neither, but it has been seen
    max_start_snap_m: float = 0.5  # a robot too close to a wall starts from the nearest cell it may be on, if this near
    switch_margin_m: float = 1.0  # the explorer leaves its frontier only for one whose score is better by this much
    same_frontier_m: float = 1.0  # a frontier this close to the old goal is the one the robot was driving to
    give_up_radius_m: float = 1.0  # after giving up on a goal, frontiers with a goal this close to it are skipped


@dataclass
class Frontier:
    """One connected piece of the border."""

    cells: np.ndarray  # (K, 2): the free cells that touch unknown space. The robot can reach at least one of them
    goal: tuple[int, int]  # of the cells it can reach, the one nearest to the middle
    size_m: float
    distance_m: float  # the shortest known path from the robot to the goal
    score: float  # distance_m - gain_weight * size_m, lower is better

    def gap_cells(self, cell: tuple[int, int]) -> float:
        """Distance from ``cell`` to the nearest cell of this frontier, in cells."""
        d = self.cells - np.asarray(cell)
        return float(np.sqrt((d * d).sum(axis=1).min()))


def classify(grid: np.ndarray, cfg: FrontierCfg | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split an occupancy grid into three masks: free, occupied, unknown."""
    cfg = cfg or FrontierCfg()
    g = np.asarray(grid)
    unknown = g < 0
    occupied = g >= cfg.occupied_min
    free = (g >= 0) & (g <= cfg.free_max)
    return free, occupied, unknown


def traversable_mask(free: np.ndarray, occupied: np.ndarray, radius_cells: float) -> np.ndarray:
    """The cells the robot's centre may be on: free, and farther than ``radius_cells`` from every occupied cell.

    Unknown cells do not count as obstacles, or the robot could never stand on a frontier.
    """
    if not occupied.any():
        return free.copy()
    clearance = ndimage.distance_transform_edt(~occupied)
    return free & (clearance > radius_cells)


def frontier_mask(free: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """The free cells with an unknown cell above, below, left or right of them.

    Outside the grid counts as unknown, because a SLAM map grows.
    """
    u = np.pad(unknown, 1, constant_values=True)
    touches_unknown = u[:-2, 1:-1] | u[2:, 1:-1] | u[1:-1, :-2] | u[1:-1, 2:]
    return free & touches_unknown


def distance_field(traversable: np.ndarray, start: tuple[int, int], resolution: float = 1.0) -> np.ndarray:
    """Length of the shortest path from ``start`` to every cell, ``inf`` where there is none.

    Dijkstra with the moves of drone_lab's A* (``teaming/planner.py``): to all 8 neighbours, but diagonally only when
    both cells beside the step are traversable, so no corner is cut.
    """
    ny, nx = traversable.shape
    # a ring of blocked cells around the grid saves every check of the bounds
    w = nx + 2
    padded = np.zeros((ny + 2, w), dtype=bool)
    padded[1:-1, 1:-1] = traversable
    free = padded.ravel().tolist()
    dist = [math.inf] * len(free)
    s = (int(start[0]) + 1) * w + (int(start[1]) + 1)
    if free[s]:
        straight = float(resolution)
        diagonal = SQRT2 * float(resolution)
        axis_moves = (1, -1, w, -w)
        # a diagonal move, and the two straight ones beside it
        diag_moves = ((w + 1, w, 1), (w - 1, w, -1), (-w + 1, -w, 1), (-w - 1, -w, -1))
        dist[s] = 0.0
        heap = [(0.0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue  # an old entry: u was already reached by a shorter path
            nd = d + straight
            for move in axis_moves:
                v = u + move
                if free[v] and nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
            nd = d + diagonal
            for move, a1, a2 in diag_moves:
                v = u + move
                if free[v] and free[u + a1] and free[u + a2] and nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
    return np.asarray(dist).reshape(ny + 2, w)[1:-1, 1:-1]


def nearest_cell(mask: np.ndarray, cell: tuple[int, int], max_cells: float) -> tuple[int, int] | None:
    """``cell`` itself if ``mask`` is set there, otherwise the nearest set cell within ``max_cells``, or None."""
    iy, ix = int(cell[0]), int(cell[1])
    ny, nx = mask.shape
    if not (0 <= iy < ny and 0 <= ix < nx):
        return None
    if mask[iy, ix]:
        return iy, ix
    if not mask.any():
        return None
    dist, (near_y, near_x) = ndimage.distance_transform_edt(~mask, return_indices=True)
    if dist[iy, ix] > max_cells:
        return None
    return int(near_y[iy, ix]), int(near_x[iy, ix])


def find_frontiers(
    grid: np.ndarray, robot_cell: tuple[int, int], resolution: float, cfg: FrontierCfg | None = None
) -> list[Frontier]:
    """The frontiers the robot can reach, best first.

    The list is empty when nothing is left to explore, and also when the robot is off the grid or farther than
    ``max_start_snap_m`` from every cell it may be on.
    """
    cfg = cfg or FrontierCfg()
    free, occupied, unknown = classify(grid, cfg)
    traversable = traversable_mask(free, occupied, cfg.robot_radius_m / resolution)
    start = nearest_cell(traversable, robot_cell, cfg.max_start_snap_m / resolution)
    if start is None:
        return []
    distance = distance_field(traversable, start, resolution)
    reachable = np.isfinite(distance)

    frontiers = []
    for cells in _connected_pieces(frontier_mask(free, unknown)):
        # All cells count for the length, not only those the robot can stand on: between walls that is a narrow strip,
        # and a wide opening would be dropped as a short one.
        size_m = len(cells) * resolution
        if size_m < cfg.min_frontier_m:
            continue
        standable = cells[reachable[cells[:, 0], cells[:, 1]]]
        if len(standable) == 0:
            continue
        offset = standable - cells.mean(axis=0)
        goal = standable[int(np.argmin((offset * offset).sum(axis=1)))]
        goal = (int(goal[0]), int(goal[1]))
        distance_m = float(distance[goal])
        frontiers.append(Frontier(cells, goal, size_m, distance_m, score=distance_m - cfg.gain_weight * size_m))
    # the goal breaks ties, so that the order does not depend on how the pieces happen to be numbered
    frontiers.sort(key=lambda f: (f.score, f.goal))
    return frontiers


def _connected_pieces(mask: np.ndarray) -> list[np.ndarray]:
    """The cells ``(K, 2)`` of every group of touching cells, diagonals included."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return []
    iy, ix = np.nonzero(labels)
    order = np.argsort(labels[iy, ix], kind="stable")
    cells = np.stack([iy[order], ix[order]], axis=1)
    sizes = np.bincount(labels[iy, ix], minlength=count + 1)[1:]
    return np.split(cells, np.cumsum(sizes)[:-1])


class Explorer:
    """Picks the frontier to drive to, call after call, until none is left.

    It keeps its target. A frontier shrinks while the robot looks at it, so its score gets worse on the way there, and
    without ``switch_margin_m`` another one could overtake it by a hair at every step.
    """

    def __init__(self, cfg: FrontierCfg | None = None):
        self.cfg = cfg or FrontierCfg()
        self.target: Frontier | None = None  # None before the first update and when nothing is left
        self.abandoned: list[tuple[int, int]] = []  # goals given up on
        self.switches = 0  # how often it left a frontier that was still there for a better one

    def update(self, grid: np.ndarray, robot_cell: tuple[int, int], resolution: float) -> Frontier | None:
        """The frontier to drive to on this map, or None when there is nothing left to explore."""
        cfg = self.cfg
        frontiers = find_frontiers(grid, robot_cell, resolution, cfg)
        skip_cells = cfg.give_up_radius_m / resolution
        frontiers = [f for f in frontiers if all(math.dist(f.goal, a) > skip_cells for a in self.abandoned)]
        if not frontiers:
            self.target = None
            return None
        best = frontiers[0]
        if self.target is not None:
            old_goal = self.target.goal
            nearest = min(frontiers, key=lambda f: f.gap_cells(old_goal))
            still_there = nearest.gap_cells(old_goal) * resolution <= cfg.same_frontier_m
            if still_there and nearest is not best:
                if best.score > nearest.score - cfg.switch_margin_m:
                    best = nearest  # not better by enough: stay with the old one
                else:
                    self.switches += 1
        self.target = best
        return best

    def give_up(self) -> None:
        """The robot cannot get to its target: do not offer it again, nor a frontier with a goal near it."""
        if self.target is not None:
            self.abandoned.append(self.target.goal)
            self.target = None
