"""Where a legged robot can walk on an elevation grid, and what each metre costs it.

A cell is no-go where the terrain breaks a limit, where nothing was measured, under a known object or on an obstacle
cell, and within the robot's radius of any of these. Arrays are ``(ny, nx)``, row = y index, as in
:class:`~drone_lab.mapping.GridSpec`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from drone_lab.mapping import GridSpec

from .terrain_features import fill_small_holes, mean_height, plane_fit, step_height, window_cells

Box = tuple[int, int, int, int]  # cells iy0, iy1, ix0, ix1, the ends exclusive


@dataclass(frozen=True)
class TraversabilityCfg:
    """What the robot can walk on, and what it avoids (defaults: a Go2)."""

    max_slope_deg: float = 22.0  # the Go2's training slopes end at 21.8 deg
    max_climb_deg: float | None = None
    """Steepest climb in the direction of travel. Below ``max_slope_deg`` the robot may go down what it cannot go up."""
    max_step_m: float = 0.12  # highest ledge; the Go2's training stairs end there
    max_roughness_m: float = 0.05  # RMS distance of the ground from the fitted plane
    footprint_radius_m: float = 0.35  # disk of the plane fit, about half the body length
    step_radius_m: float = 0.25  # half-size of the window searched for ledges
    robot_radius_m: float = 0.35  # distance the robot's centre keeps from anything no-go
    inflation_buffer_m: float = 0.8  # beyond that distance, ground this close to a no-go cell costs more
    w_slope: float = 6.0
    w_cross_slope: float = 0.0  # slope across the direction of travel (0: the cost has no direction)
    w_step: float = 4.0
    w_roughness: float = 3.0
    w_inflation: float = 3.0
    unknown_is_lethal: bool = True
    unknown_cost: float = 6.0  # added per metre of unknown ground if that is not no-go
    fill_holes_iterations: int = 2  # rounds of filling single unknown cells from their neighbours
    fill_holes_min_neighbors: int = 5  # known neighbours (of 8) a cell needs to be filled
    min_valid_fraction: float = 0.6  # part of the plane-fit disk that must be known

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Footprint:
    """Ground an object covers [m, world frame]: a circle, or the polygon if there is one."""

    x: float
    y: float
    radius: float
    label: str = ""
    polygon: tuple[tuple[float, float], ...] | None = None


@dataclass
class TerrainLayers:
    """What the elevation alone says about every cell."""

    elevation: np.ndarray  # [m], small holes filled, NaN = unknown
    gradient: np.ndarray  # (2, ny, nx): dz/dx, dz/dy of the fitted plane
    slope_deg: np.ndarray
    step: np.ndarray  # [m]
    roughness: np.ndarray  # [m]
    unknown: np.ndarray
    lethal_terrain: np.ndarray  # over a limit, or unknown if that is no-go


@dataclass
class TraversabilityMap(TerrainLayers):
    """The robot's cost map: the terrain, the objects on it and the cost per metre of every cell."""

    grid: GridSpec
    cfg: TraversabilityCfg
    footprints: list[Footprint]
    lethal_objects: np.ndarray  # under a footprint
    lethal_obstacles: np.ndarray  # marked by the caller
    lethal: np.ndarray = field(init=False)  # all no-go cells, inflated by the robot's radius
    clearance: np.ndarray = field(init=False)  # [m] to the nearest no-go cell before the inflation, inf without one
    cost: np.ndarray = field(init=False)  # per metre: 1 on flat open ground, inf where lethal

    def __post_init__(self):
        self.update_clearance()
        self.cost = np.empty(self.grid.shape)
        self.update_cost(np.s_[:, :])

    def update_clearance(self) -> None:
        """Bring ``clearance`` and ``lethal`` up to date with the no-go cells."""
        core = self.lethal_terrain | self.lethal_objects | self.lethal_obstacles
        if core.any():
            self.clearance = ndimage.distance_transform_edt(~core) * self.grid.resolution
        else:
            self.clearance = np.full(core.shape, np.inf)
        self.lethal = core | (self.clearance < self.cfg.robot_radius_m)

    def update_cost(self, cells: tuple[slice, slice]) -> None:
        """Compute the cost of these cells from the other layers.

        Slope, step and roughness count by the square of their share of the limit, so half the limit costs a quarter
        of the weight. The clearance counts the same way, from 0 at the buffer's outer edge to 1 at its inner one.
        """
        c = self.cfg

        def share(layer: np.ndarray, limit: float) -> np.ndarray:
            return np.square(np.clip(np.nan_to_num(layer[cells]) / max(limit, 1e-9), 0.0, 1.0))

        cost = 1.0 + c.w_slope * share(self.slope_deg, c.max_slope_deg)
        cost += c.w_step * share(self.step, c.max_step_m)
        cost += c.w_roughness * share(self.roughness, c.max_roughness_m)
        if c.inflation_buffer_m > 0:
            closeness = 1.0 - (self.clearance[cells] - c.robot_radius_m) / c.inflation_buffer_m
            cost += c.w_inflation * np.square(np.clip(closeness, 0.0, 1.0))
        if not c.unknown_is_lethal:
            cost += np.where(self.unknown[cells], c.unknown_cost, 0.0)
        cost[self.lethal[cells]] = np.inf
        self.cost[cells] = cost

    def cross_slope_cost(self, ux: float, uy: float) -> np.ndarray:
        """Extra cost per metre of crossing each cell in the direction ``(ux, uy)`` (unit vector)."""
        return self._cross_slope_cost(*np.nan_to_num(self.gradient), ux, uy)

    def cross_slope_cost_at(self, xy: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """:meth:`cross_slope_cost` at points ``(N, 2)``, each with its own unit direction ``(N, 2)``."""
        if self.cfg.w_cross_slope <= 0.0:
            return np.zeros(len(xy))
        return self._cross_slope_cost(*self.gradient_at(xy).T, *directions.T)

    def _cross_slope_cost(self, gx, gy, ux, uy) -> np.ndarray:
        across_deg = np.degrees(np.arctan(np.abs(gy * ux - gx * uy)))
        share = np.clip(across_deg / max(self.cfg.max_slope_deg, 1e-9), 0.0, 1.0)
        return self.cfg.w_cross_slope * np.square(share)

    @property
    def climb_limited(self) -> bool:
        """Climbing has a tighter limit than walking down or across."""
        return self.cfg.max_climb_deg is not None and self.cfg.max_climb_deg < self.cfg.max_slope_deg

    def no_climb(self, ux: float, uy: float) -> np.ndarray:
        """Cells that rise too steeply in the direction ``(ux, uy)`` (unit vector) for the robot to climb."""
        if not self.climb_limited:
            return np.zeros(self.grid.shape, dtype=bool)
        return self._too_steep_to_climb(*np.nan_to_num(self.gradient), ux, uy)

    def no_climb_at(self, xy: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """:meth:`no_climb` at points ``(N, 2)``, each with its own unit direction ``(N, 2)``."""
        if not self.climb_limited:
            return np.zeros(len(xy), dtype=bool)
        return self._too_steep_to_climb(*self.gradient_at(xy).T, *directions.T)

    def _too_steep_to_climb(self, gx, gy, ux, uy) -> np.ndarray:
        return gx * ux + gy * uy > math.tan(math.radians(self.cfg.max_climb_deg))

    def world_to_cell(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(iy, ix, inside the grid)`` of world points."""
        ix, iy, inside = self.grid.cell_index(x, y)
        return iy, ix, inside

    def cell_to_world(self, iy: ArrayLike, ix: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)`` of cell centres [m]."""
        res = self.grid.resolution
        return self.grid.x_min + (np.asarray(ix) + 0.5) * res, self.grid.y_min + (np.asarray(iy) + 0.5) * res

    def sample(self, layer: np.ndarray, xy: np.ndarray, outside: float = np.nan) -> np.ndarray:
        """Value of ``layer`` in the cells under points ``(N, 2)``, ``outside`` beyond the grid."""
        iy, ix, inside = self.world_to_cell(xy[:, 0], xy[:, 1])
        out = np.full(len(xy), outside, dtype=float)
        out[inside] = layer[iy[inside], ix[inside]]
        return out

    def gradient_at(self, xy: np.ndarray) -> np.ndarray:
        """Gradient ``(N, 2)`` of the ground under points ``(N, 2)``, 0 where unknown."""
        return np.nan_to_num(np.column_stack([self.sample(layer, xy) for layer in self.gradient]))

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        """Height of the ground under points ``(N, 2)`` [m], bilinear; NaN where unknown or off the grid."""
        g = self.grid
        fx = (xy[:, 0] - g.x_min) / g.resolution - 0.5
        fy = (xy[:, 1] - g.y_min) / g.resolution - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, g.nx - 1)
        y0 = np.clip(np.floor(fy).astype(int), 0, g.ny - 1)
        x1 = np.clip(x0 + 1, 0, g.nx - 1)
        y1 = np.clip(y0 + 1, 0, g.ny - 1)
        tx = np.clip(fx - x0, 0.0, 1.0)
        ty = np.clip(fy - y0, 0.0, 1.0)
        z = self.elevation
        near = (1 - tx) * z[y0, x0] + tx * z[y0, x1]
        far = (1 - tx) * z[y1, x0] + tx * z[y1, x1]
        out = (1 - ty) * near + ty * far
        out = np.where(np.isfinite(out), out, self.sample(z, xy))  # the nearest cell, if one of the four is unknown
        _, _, inside = self.world_to_cell(xy[:, 0], xy[:, 1])
        out[~inside] = np.nan
        return out

    def free_fraction(self) -> float:
        """Part of the cells the robot's centre may be on."""
        return float(np.mean(~self.lethal))

    def summary(self) -> dict:
        """How much of the map is no-go, and why, for the logs and the run's summary."""
        c = self.cfg
        return {
            "cells": int(self.lethal.size),
            "resolution_m": self.grid.resolution,
            "free_fraction": round(self.free_fraction(), 4),
            "lethal_slope_fraction": round(float(np.mean(self.slope_deg > c.max_slope_deg)), 4),
            "lethal_step_fraction": round(float(np.mean(self.step > c.max_step_m)), 4),
            "lethal_roughness_fraction": round(float(np.mean(self.roughness > c.max_roughness_m)), 4),
            "unknown_fraction": round(float(np.mean(self.unknown)), 4),
            "object_fraction": round(float(np.mean(self.lethal_objects)), 4),
            "surface_obstacle_fraction": round(float(np.mean(self.lethal_obstacles)), 4),
            "num_footprints": len(self.footprints),
        }


def points_in_polygon(px: np.ndarray, py: np.ndarray, polygon: ArrayLike) -> np.ndarray:
    """Which points lie inside a polygon (even-odd rule); ``px`` and ``py`` may broadcast."""
    corners = np.asarray(polygon, dtype=float).reshape(-1, 2)
    inside = np.zeros(np.broadcast(px, py).shape, dtype=bool)
    xj, yj = corners[-1]
    for xi, yi in corners:
        crosses = (yi > py) != (yj > py)
        with np.errstate(divide="ignore", invalid="ignore"):  # level edges, which never count as crossed
            x_cross = (xj - xi) * (py - yi) / (yj - yi) + xi
        inside ^= crosses & (px < x_cross)
        xj, yj = xi, yi
    return inside


def cell_window(grid: GridSpec, low_xy: ArrayLike, high_xy: ArrayLike) -> tuple[slice, slice]:
    """Rows and columns of the cells between two corners [m], as far as they are on the grid."""

    def span(low: float, high: float, origin: float, cells: int) -> slice:
        first = math.floor((low - origin) / grid.resolution)
        last = math.ceil((high - origin) / grid.resolution)
        return slice(max(0, first), max(0, min(cells, last + 1)))

    return (
        span(low_xy[1], high_xy[1], grid.y_min, grid.ny),
        span(low_xy[0], high_xy[0], grid.x_min, grid.nx),
    )


def rasterize_footprints(grid: GridSpec, footprints: Iterable[Footprint]) -> np.ndarray:
    """Mask of the cells whose centre a footprint covers. Even the smallest or thinnest one marks some cell."""
    mask = np.zeros(grid.shape, dtype=bool)
    for footprint in footprints:
        if footprint.polygon is None:
            _mark_circle(mask, grid, footprint)
        else:
            _mark_polygon(mask, grid, np.asarray(footprint.polygon, dtype=float))
    return mask


def _mark_circle(mask: np.ndarray, grid: GridSpec, circle: Footprint) -> None:
    centre, r = np.array([circle.x, circle.y]), circle.radius
    if not np.isfinite(centre).all():  # a pin without a position
        return
    window = cell_window(grid, centre - r, centre + r)
    if mask[window].size == 0:
        return
    xs, ys = grid.cell_centers()
    dx, dy = xs[window[1]] - circle.x, ys[window[0]] - circle.y
    inside = dx**2 + dy[:, None] ** 2 <= r * r
    mask[window] |= inside
    if not inside.any():
        ix, iy, _ = grid.cell_index(circle.x, circle.y)
        mask[np.clip(iy, 0, grid.ny - 1), np.clip(ix, 0, grid.nx - 1)] = True


def _mark_polygon(mask: np.ndarray, grid: GridSpec, corners: np.ndarray) -> None:
    rows, cols = cell_window(grid, corners.min(axis=0), corners.max(axis=0))
    xs, ys = grid.cell_centers()
    mask[rows, cols] |= points_in_polygon(xs[cols], ys[rows][:, None], corners)
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):  # the cells under the outline
        n = max(2, math.ceil(np.linalg.norm(b - a) / (0.5 * grid.resolution)) + 1)
        points = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        ix, iy, inside = grid.cell_index(points[:, 0], points[:, 1])
        mask[iy[inside], ix[inside]] = True


def checked_elevation(elevation: np.ndarray, grid: GridSpec) -> np.ndarray:
    """A copy of the heights as floats, refused if they are not on ``grid``."""
    z = np.array(elevation, dtype=float)
    if z.shape != grid.shape:
        raise ValueError(f"elevation shape {z.shape} does not match the grid {grid.shape}")
    return z


def checked_obstacles(obstacles: np.ndarray | None, grid: GridSpec) -> np.ndarray:
    """A copy of the obstacle mask (all False for None), refused if it is no boolean mask on ``grid``."""
    if obstacles is None:
        return np.zeros(grid.shape, dtype=bool)
    mask = np.array(obstacles)
    if mask.dtype != bool or mask.shape != grid.shape:
        raise ValueError(
            f"obstacles must be a boolean mask of the grid's shape {grid.shape}, got {mask.dtype} {mask.shape}"
        )
    return mask


def terrain_layers(
    elevation: np.ndarray, resolution: float, cfg: TraversabilityCfg, z_ref: float | None = None
) -> TerrainLayers:
    """Fill the small holes and compute slope, step and roughness of every cell (``z_ref``: see :func:`plane_fit`)."""
    z, _ = fill_small_holes(elevation, cfg.fill_holes_iterations, cfg.fill_holes_min_neighbors)
    gradient, roughness, valid = plane_fit(z, resolution, cfg.footprint_radius_m, cfg.min_valid_fraction, z_ref)
    step = step_height(z, resolution, cfg.step_radius_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gradient[0], gradient[1])))
    lethal = (slope_deg > cfg.max_slope_deg) | (step > cfg.max_step_m) | (roughness > cfg.max_roughness_m)
    if cfg.unknown_is_lethal:
        lethal |= ~valid
    return TerrainLayers(z, gradient, slope_deg, step, roughness, ~valid, lethal)


def terrain_reach_cells(resolution: float, cfg: TraversabilityCfg) -> int:
    """How many cells away a changed height can still change :func:`terrain_layers`."""
    window = max(window_cells(cfg.footprint_radius_m, resolution), window_cells(cfg.step_radius_m, resolution))
    return cfg.fill_holes_iterations + window


def compute_traversability(
    elevation: np.ndarray,
    grid: GridSpec,
    cfg: TraversabilityCfg | None = None,
    footprints: Iterable[Footprint] = (),
    obstacles: np.ndarray | None = None,
    *,
    z_ref: float | None = None,
) -> TraversabilityMap:
    """The cost map of an elevation grid [m, NaN = unknown] with objects and other obstacle cells (boolean mask).

    ``z_ref`` is the height the plane fits are centred on (see :func:`plane_fit`).
    """
    cfg = cfg or TraversabilityCfg()
    terrain = terrain_layers(checked_elevation(elevation, grid), grid.resolution, cfg, z_ref)
    footprints = list(footprints)
    return TraversabilityMap(
        **vars(terrain),
        grid=grid,
        cfg=cfg,
        footprints=footprints,
        lethal_objects=rasterize_footprints(grid, footprints),
        lethal_obstacles=checked_obstacles(obstacles, grid),
    )


class IncrementalTraversability:
    """A cost map that is kept up to date while the robot's own sensor changes a few cells at a time.

    :attr:`map` is updated in place and equals :func:`compute_traversability` on the current inputs.
    """

    def __init__(
        self,
        elevation: np.ndarray,
        grid: GridSpec,
        cfg: TraversabilityCfg | None = None,
        footprints: Iterable[Footprint] = (),
        obstacles: np.ndarray | None = None,
    ):
        self.elevation = checked_elevation(elevation, grid)  # the heights the map was computed from
        self.map = compute_traversability(self.elevation, grid, cfg, footprints, obstacles)
        self.z_ref = mean_height(self.map.elevation)  # kept, so that a window gets the same numbers as the whole grid
        self.reach = terrain_reach_cells(grid.resolution, self.map.cfg)
        self.updates = 0  # those that changed something

    def update(
        self,
        elevation: np.ndarray | None = None,
        obstacles: np.ndarray | None = None,
        *,
        tolerance_m: float = 0.0,
    ) -> Box | None:
        """Take in new heights and obstacle cells for the whole grid (None: as before).

        A cell whose height moved by no more than ``tolerance_m`` keeps the old one. Returns the box of cells whose
        cost may have changed, None if nothing did.
        """
        m = self.map
        boxes = []
        if elevation is not None:
            boxes.append(self._update_terrain(checked_elevation(elevation, m.grid), tolerance_m))
        if obstacles is not None:
            mask = checked_obstacles(obstacles, m.grid)
            boxes.append(_bounding_box(mask != m.lethal_obstacles))
            m.lethal_obstacles = mask
        if not any(boxes):  # all None
            return None
        clearance_before = m.clearance
        m.update_clearance()
        boxes.append(_bounding_box(m.clearance != clearance_before))

        boxes = [box for box in boxes if box is not None]
        iy0, ix0 = min(b[0] for b in boxes), min(b[2] for b in boxes)
        iy1, ix1 = max(b[1] for b in boxes), max(b[3] for b in boxes)
        m.update_cost(np.s_[iy0:iy1, ix0:ix1])
        self.updates += 1
        return iy0, iy1, ix0, ix1

    def _update_terrain(self, z: np.ndarray, tolerance_m: float) -> Box | None:
        """Recompute the terrain layers around the changed heights. Returns the cells they may have changed in."""
        m = self.map
        appeared_or_vanished = np.isfinite(z) != np.isfinite(self.elevation)
        changed = appeared_or_vanished | (np.abs(z - self.elevation) > tolerance_m)
        box = _bounding_box(changed)
        if box is None:
            return None
        self.elevation[changed] = z[changed]
        # the cells within reach of a change are new, and computing them takes the heights within their own reach
        inner = _grown(box, self.reach, m.grid.shape)
        outer = _grown(box, 2 * self.reach, m.grid.shape)
        window = terrain_layers(
            self.elevation[outer[0] : outer[1], outer[2] : outer[3]], m.grid.resolution, m.cfg, self.z_ref
        )
        source = np.s_[..., inner[0] - outer[0] : inner[1] - outer[0], inner[2] - outer[2] : inner[3] - outer[2]]
        target = np.s_[..., inner[0] : inner[1], inner[2] : inner[3]]
        for name, layer in vars(window).items():
            getattr(m, name)[target] = layer[source]
        return inner


def _bounding_box(mask: np.ndarray) -> Box | None:
    """The smallest box around the set cells, None without any."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _grown(box: Box, cells: int, shape: tuple[int, int]) -> Box:
    iy0, iy1, ix0, ix1 = box
    return max(0, iy0 - cells), min(shape[0], iy1 + cells), max(0, ix0 - cells), min(shape[1], ix1 + cells)
