"""Online mapping: what the walking robot's own sensor sees, fused into the planning grid (numpy only).

The route is planned on the drone's map: the elevation of the bare terrain (the drone's mapping rays hit only the
terrain mesh), the pins of what the detector found and, from a ground-station report, the surface map of what the
camera saw standing on the terrain. A tree is never pinned and the detector misses things, so the robot looks
for itself while it walks. :class:`RobotMap` keeps, per cell of the planning grid, the statistics of the robot's
3-D ray hits (world frame): how many, the lowest, the highest and their sum. From them:

* **seen**: the cell has at least :attr:`RobotMapCfg.min_hits` hits. Hits farther than
  :attr:`RobotMapCfg.max_range_m` from the sensor are not fused: close range, where the hits are dense and a small
  heading error moves them little.
* **obstacle**: something stands more than :attr:`RobotMapCfg.obstacle_height_m` above the ground: the highest hit
  against the drone's elevation, which is the bare terrain, or against the cell's own lowest hit where the drone
  map knows nothing. The drone's surface map gets the same test
  (:func:`~drone_lab.teaming.inputs.surface_obstacles`), with the robot's hits as the surface here.
* **precedence**: where the robot has seen a cell, its view replaces the drone's. The obstacle cells are the
  robot's (a cell of the drone's surface map that the robot saw empty is open again; one the robot saw an object in
  is closed). The elevation of a seen open cell is the mean of the robot's hits where the drone map knows nothing
  or where the two differ by more than :attr:`RobotMapCfg.height_disagreement_m`; closer than that they agree, and
  the drone's height stays: it averages the whole cell, while the robot's few hits sample one side of it, which on a
  slope near the robot's limit would be enough to tip the fitted slope over it. A seen obstacle cell keeps the
  drone's ground height (the obstacle itself is no-go and inflated like every other), or the lowest hit where the
  drone map has none. Unseen cells keep the drone's map as it is. Pins are the drone's and stay.

:meth:`RobotMap.elevation` and :meth:`RobotMap.obstacles` are the fused inputs of the traversability analysis;
:class:`~drone_lab.teaming.traversability.IncrementalTraversability` keeps the cost map up to date with them.
Arrays are ``(ny, nx)`` like the planning grid's.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from drone_lab.mapping import GridSpec

__all__ = ["RobotMap", "RobotMapCfg"]


@dataclass(frozen=True)
class RobotMapCfg:
    """Settings of the robot's own map."""

    obstacle_height_m: float = 0.2
    """Something standing more than this above the ground is an obstacle [m] (the drone's surface map uses the same
    test, ``--obstacle_height``)."""

    min_hits: int = 2
    """Hits a cell needs before the robot's view of it counts; with fewer the drone's map stays."""

    max_range_m: float = 6.0
    """Only hits this close to the sensor, horizontally, are fused [m]."""

    height_disagreement_m: float = 0.1
    """The robot's height of an open cell replaces the drone's only where they differ by more than this [m]."""

    elevation_tolerance_m: float = 0.03
    """A height the robot measures that differs from the one the traversability was computed with by less than
    this does not trigger a new computation there [m]
    (:meth:`~drone_lab.teaming.traversability.IncrementalTraversability.update`)."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


class RobotMap:
    """The robot's own hits on the planning grid, fused with the drone's map (see the module docstring)."""

    def __init__(
        self,
        grid: GridSpec,
        elevation: np.ndarray,
        obstacles: np.ndarray | None = None,
        cfg: RobotMapCfg | None = None,
    ):
        """
        Args:
            grid: The planning grid.
            elevation: The drone's elevation on it [m] (NaN = unknown), after the apron fill: the bare terrain.
            obstacles: The drone's obstacle cells (the surface map's), or None.
            cfg: Settings (default: :class:`RobotMapCfg`).
        """
        self.grid = grid
        self.cfg = cfg or RobotMapCfg()
        self.prior_elevation = np.array(elevation, dtype=float)
        if self.prior_elevation.shape != grid.shape:
            raise ValueError(f"elevation shape {self.prior_elevation.shape} does not match the grid {grid.shape}")
        if obstacles is None:
            self.prior_obstacles = np.zeros(grid.shape, dtype=bool)
        else:
            mask = np.asarray(obstacles)
            if mask.dtype != bool or mask.shape != grid.shape:
                raise ValueError(
                    f"obstacles must be a boolean mask of the grid's shape {grid.shape}, got {mask.dtype} {mask.shape}"
                )
            self.prior_obstacles = mask.copy()
        self.count = np.zeros(grid.shape, dtype=np.int64)
        """Hits per cell."""
        self.z_min = np.full(grid.shape, np.inf)
        """Lowest hit per cell [m] (inf without hits)."""
        self.z_max = np.full(grid.shape, -np.inf)
        """Highest hit per cell [m] (-inf without hits)."""
        self.z_sum = np.zeros(grid.shape)
        """Sum of the hit heights per cell [m]."""
        self.num_hits = 0
        """Hits fused so far."""

    # ------------------------------------------------------------------------------------------------- input
    def add_hits(self, points: np.ndarray, origin_xy: np.ndarray | None = None) -> np.ndarray:
        """Fuse ray hits ``(N, 3)`` [m, world frame]; misses (non-finite rows) and hits off the grid are dropped.

        Args:
            points: The hits.
            origin_xy: The sensor's position ``(x, y)``: hits farther than :attr:`RobotMapCfg.max_range_m` from it
                are dropped (None: no range limit).

        Returns:
            Flat indices (into ``(ny, nx)``) of the cells that got hits, sorted, without repeats.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        keep = np.all(np.isfinite(pts), axis=1)
        if origin_xy is not None:
            ox, oy = float(origin_xy[0]), float(origin_xy[1])
            keep &= np.hypot(pts[:, 0] - ox, pts[:, 1] - oy) <= self.cfg.max_range_m
        pts = pts[keep]
        ix, iy, inside = self.grid.cell_index(pts[:, 0], pts[:, 1])
        cell = (iy * self.grid.nx + ix)[inside]
        if len(cell) == 0:
            return np.zeros(0, dtype=np.int64)
        z = pts[inside, 2]
        n_cells = self.grid.nx * self.grid.ny
        self.count.reshape(-1)[:] += np.bincount(cell, minlength=n_cells)
        self.z_sum.reshape(-1)[:] += np.bincount(cell, weights=z, minlength=n_cells)
        np.minimum.at(self.z_min.reshape(-1), cell, z)
        np.maximum.at(self.z_max.reshape(-1), cell, z)
        self.num_hits += len(cell)
        return np.unique(cell)

    # ------------------------------------------------------------------------------------------------ layers
    @property
    def seen(self) -> np.ndarray:
        """Cells with at least :attr:`RobotMapCfg.min_hits` hits."""
        return self.count >= self.cfg.min_hits

    def ground_reference(self) -> np.ndarray:
        """Ground the obstacle test measures from [m]: the drone's elevation, else the cell's lowest hit."""
        return np.where(np.isfinite(self.prior_elevation), self.prior_elevation, self.z_min)

    def robot_obstacles(self) -> np.ndarray:
        """Seen cells whose highest hit stands more than :attr:`RobotMapCfg.obstacle_height_m` above the ground."""
        with np.errstate(invalid="ignore"):
            tall = (self.z_max - self.ground_reference()) > self.cfg.obstacle_height_m
        return self.seen & tall

    def elevation(self) -> np.ndarray:
        """Fused elevation [m]: the mean of the robot's hits in seen open cells the drone map does not know or
        disagrees with (by more than :attr:`RobotMapCfg.height_disagreement_m`), the drone's elsewhere; a seen
        obstacle cell the drone map does not know gets its lowest hit."""
        seen = self.seen
        obstacle = self.robot_obstacles()
        out = self.prior_elevation.copy()
        known = np.isfinite(self.prior_elevation)
        mean = np.where(seen, self.z_sum / np.maximum(self.count, 1), np.nan)
        with np.errstate(invalid="ignore"):
            differs = np.abs(mean - self.prior_elevation) > self.cfg.height_disagreement_m
        take = seen & ~obstacle & (~known | differs)
        out[take] = mean[take]
        fill = seen & obstacle & ~known
        out[fill] = self.z_min[fill]
        return out

    def obstacles(self) -> np.ndarray:
        """Fused obstacle cells: the robot's where it has seen the cell, the drone's elsewhere."""
        return np.where(self.seen, self.robot_obstacles(), self.prior_obstacles)

    def found_cells(self, open_cells: np.ndarray) -> np.ndarray:
        """The robot's obstacle cells among ``open_cells`` (e.g. the cells the drone's map gave no reason to avoid:
        no terrain limit, no pin, no surface obstacle)."""
        return self.robot_obstacles() & np.asarray(open_cells, dtype=bool)

    def cleared_cells(self) -> np.ndarray:
        """Obstacle cells of the drone's surface map that the robot saw and found open."""
        return self.seen & ~self.robot_obstacles() & self.prior_obstacles
