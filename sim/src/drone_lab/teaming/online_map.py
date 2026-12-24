"""The walking robot's own map: the ground and obstacles its range sensor hits, on the grid the route is planned on.

The drone's map misses what the detector missed. Where the robot has seen a cell itself, its view counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drone_lab.mapping import GridSpec

from .traversability import checked_elevation, checked_obstacles


@dataclass(frozen=True)
class RobotMapCfg:
    obstacle_height_m: float = 0.2  # what stands higher above the ground is an obstacle
    min_hits: int = 2  # hits before the robot's view of a cell counts
    max_range_m: float = 6.0  # farther hits are dropped: sparse, and off by more when the heading is
    height_disagreement_m: float = 0.1  # open ground takes the robot's height only if it differs by more
    elevation_tolerance_m: float = 0.03  # a smaller change of height does not recompute the cost map


class RobotMap:
    """The robot's hits per cell, on top of the drone's elevation (NaN = unknown) and obstacle cells."""

    def __init__(
        self,
        grid: GridSpec,
        elevation: np.ndarray,
        obstacles: np.ndarray | None = None,
        cfg: RobotMapCfg | None = None,
    ):
        self.grid = grid
        self.cfg = cfg or RobotMapCfg()
        self.prior_elevation = checked_elevation(elevation, grid)
        self.prior_obstacles = checked_obstacles(obstacles, grid)
        self.count = np.zeros(grid.shape, dtype=np.int64)
        self.z_min = np.full(grid.shape, np.inf)
        self.z_max = np.full(grid.shape, -np.inf)
        self.z_sum = np.zeros(grid.shape)
        self.num_hits = 0

    def add_hits(self, points: np.ndarray, origin_xy: np.ndarray | None = None) -> np.ndarray:
        """Take in ray hits ``(N, 3)`` [m, world] of a sensor at ``origin_xy`` (None: hits at any range count).

        Misses (not finite) and hits off the grid are dropped. Returns the flat indices of the cells that were hit.
        """
        points = points[np.isfinite(points).all(axis=1)]
        if origin_xy is not None:
            distance = np.hypot(points[:, 0] - origin_xy[0], points[:, 1] - origin_xy[1])
            points = points[distance <= self.cfg.max_range_m]
        ix, iy, inside = self.grid.cell_index(points[:, 0], points[:, 1])
        cell, z = (iy * self.grid.nx + ix)[inside], points[inside, 2]
        self.count += np.bincount(cell, minlength=self.count.size).reshape(self.grid.shape)
        self.z_sum += np.bincount(cell, weights=z, minlength=self.count.size).reshape(self.grid.shape)
        np.minimum.at(self.z_min.reshape(-1), cell, z)
        np.maximum.at(self.z_max.reshape(-1), cell, z)
        self.num_hits += len(cell)
        return np.unique(cell)

    @property
    def seen(self) -> np.ndarray:
        """Cells with enough hits."""
        return self.count >= self.cfg.min_hits

    def robot_obstacles(self) -> np.ndarray:
        """Seen cells with something standing on the ground."""
        # the drone's map is the bare ground; where it has none, the lowest hit has to do
        ground = np.where(np.isfinite(self.prior_elevation), self.prior_elevation, self.z_min)
        return self.seen & (self.z_max - ground > self.cfg.obstacle_height_m)

    def elevation(self) -> np.ndarray:
        """Height of the ground from both maps [m].

        Where the two about agree the drone's height stays. It averages the whole cell, the robot's few hits sample
        one side of it, and on a slope near the limit that would be enough to close the cell.
        """
        seen, obstacle = self.seen, self.robot_obstacles()
        out = self.prior_elevation.copy()
        unknown = ~np.isfinite(out)
        mean = self.z_sum / np.maximum(self.count, 1)
        differs = np.abs(mean - out) > self.cfg.height_disagreement_m
        take_mean = seen & ~obstacle & (unknown | differs)
        out[take_mean] = mean[take_mean]
        take_lowest = seen & obstacle & unknown
        out[take_lowest] = self.z_min[take_lowest]
        return out

    def obstacles(self) -> np.ndarray:
        """Obstacle cells from both maps."""
        return np.where(self.seen, self.robot_obstacles(), self.prior_obstacles)

    def found_cells(self, open_cells: np.ndarray) -> np.ndarray:
        """The robot's obstacle cells among ``open_cells``, those the drone's map gave no reason to avoid."""
        return self.robot_obstacles() & open_cells

    def cleared_cells(self) -> np.ndarray:
        """The drone's obstacle cells that the robot saw open."""
        return self.seen & ~self.robot_obstacles() & self.prior_obstacles
