"""Traversability of a 2.5D elevation grid for a legged robot (numpy + scipy only).

The elevation grid comes from the drone (``elevation_map.npy``, NaN where nothing was seen) or from the terrain
ground truth. Three terrain features are computed per cell, in the spirit of the slope / step / roughness filters
used for legged robots (Wermelinger et al., "Navigation planning for legged robots in challenging terrain",
IROS 2016):

* **slope** -- inclination of a least-squares plane fitted to the cells within ``footprint_radius_m`` (about the
  size of the robot body). Reported in degrees.
* **roughness** -- RMS residual of that plane fit [m]: bumps the plane cannot explain.
* **step** -- the largest height jump to a cell up to ``step_radius_m`` away along each axis (a square window)
  once the local slope is taken out [m].
  The local slope is the *minmod* of the one-sided differences (the smaller one when both have the same sign,
  zero otherwise), so on a smooth incline the step is ~0, while at the edge of a ledge the flat side's zero
  difference wins and the full ledge height is reported.

A cell is **lethal** when any feature exceeds its limit, when it is unknown (``unknown_is_lethal``), when it lies
inside a known object footprint (crates, vehicles, people, ... pinned by the drone), or when the caller marks it as
an obstacle (``obstacles``: e.g. the cells where the drone's camera saw something standing on the terrain,
:func:`drone_lab.teaming.inputs.surface_obstacles`). Lethal cells are then inflated by the robot radius (the robot
centre must stay that far away), and a soft cost band beyond that keeps the route away from edges when there is
room. The traversal cost of a free cell is::

    1 + w_slope (slope/max_slope)^2 + w_step (step/max_step)^2 + w_roughness (roughness/max_roughness)^2
      + w_inflation (1 - (clearance - robot_radius) / inflation_buffer)^2      (inside the buffer only)

so flat open ground costs 1 per metre and the planner pays extra for every degree of slope and every centimetre
of step it takes. Lethal cells cost ``inf``. With ``w_cross_slope`` the cost also depends on the direction of
travel: a move pays ``w_cross_slope (cross_slope/max_slope)^2`` per metre for the slope *across* its direction
(:meth:`TraversabilityMap.cross_slope_cost`), so the planner prefers to go straight up or down steep ground and
to turn where it is flat. With ``max_climb_deg`` below ``max_slope_deg`` the robot may walk down ground it cannot
walk up: a move that rises more steeply than ``max_climb_deg`` along its direction is not allowed
(:meth:`TraversabilityMap.no_climb`).

A map that changes while the robot walks (its own sensor fills in what it sees) does not need the whole analysis
again: :class:`IncrementalTraversability` recomputes the terrain features in a window around the changed cells
(how far a change reaches is :func:`terrain_reach_cells`), then the clearance and the cost, and gives the same map
as :func:`compute_traversability` on the new inputs.

Arrays are ``(ny, nx)`` with row ``iy`` = y index (the :class:`drone_lab.mapping.GridSpec` convention).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from drone_lab.mapping import GridSpec

__all__ = [
    "Footprint",
    "IncrementalTraversability",
    "TerrainLayers",
    "TraversabilityCfg",
    "TraversabilityMap",
    "compute_traversability",
    "fill_small_holes",
    "minmod",
    "plane_fit_features",
    "plane_fit_gradient",
    "points_in_polygon",
    "rasterize_footprints",
    "step_height",
    "terrain_layers",
    "terrain_reach_cells",
    "traversal_cost",
]


@dataclass(frozen=True)
class TraversabilityCfg:
    """Limits and weights of the traversability analysis (defaults: a Go2-class quadruped)."""

    max_slope_deg: float = 22.0
    """Steepest plane slope the robot may walk on [deg] (the Go2 rough-terrain curriculum tops out at 0.4 rise/run,
    i.e. 21.8 deg; today's policy got about half-way up the curriculum)."""

    max_climb_deg: float | None = None
    """Steepest climb along the direction of travel [deg] (None: no separate limit, :attr:`max_slope_deg` both
    ways). Below :attr:`max_slope_deg` it makes the map direction-dependent: a move may not rise more steeply than
    this (the plane-fit gradient along the move), while it may go down or across steeper ground, or up it at an
    angle at a gentler grade (where the cross-slope cost makes it pay). A robot that can go down what it cannot
    climb may reach places it cannot leave, so the planner checks reachability move by move."""

    max_step_m: float = 0.12
    """Highest ledge the robot may step on or off [m] (the Go2 stairs curriculum tops out at 0.12 m)."""

    max_roughness_m: float = 0.05
    """Largest RMS bumpiness around the plane fit [m] (the Go2 random-rough curriculum tops out at 0.06 m)."""

    footprint_radius_m: float = 0.35
    """Radius of the plane-fit window for slope and roughness [m] (about half the body length)."""

    step_radius_m: float = 0.25
    """Half-size of the square step window [m] (rounded to whole cells, at least one)."""

    robot_radius_m: float = 0.35
    """Clearance the robot centre needs from anything lethal [m]; lethal cells are inflated by it."""

    inflation_buffer_m: float = 0.8
    """Width of the soft-cost band beyond the lethal inflation [m]."""

    w_slope: float = 6.0
    """Cost weight of the slope term (at 15 deg a metre costs about 3.8 instead of 1)."""

    w_cross_slope: float = 0.0
    """Cost weight of the cross-slope term: the slope across the direction of travel, normalised like the slope
    term (0: the cost does not depend on the direction). With it, routes run straight up or down steep ground and
    turn where it is flat."""

    w_step: float = 4.0
    """Cost weight of the step term."""

    w_roughness: float = 3.0
    """Cost weight of the roughness term."""

    w_inflation: float = 3.0
    """Cost weight of the soft clearance band."""

    unknown_is_lethal: bool = True
    """Treat cells with no elevation (never seen by the drone) as obstacles."""

    unknown_cost: float = 6.0
    """Extra cost of an unknown cell when :attr:`unknown_is_lethal` is False."""

    fill_holes_iterations: int = 2
    """Isolated NaN cells with at least :attr:`fill_holes_min_neighbors` known 8-neighbours are filled with the
    neighbour mean, this many times (0 disables). Larger gaps stay unknown."""

    fill_holes_min_neighbors: int = 5
    """Known 8-neighbours needed to fill a hole cell."""

    min_valid_fraction: float = 0.6
    """Fraction of the plane-fit window that must be known; otherwise the cell is unknown."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass(frozen=True)
class Footprint:
    """Footprint of a known obstacle (a pinned crate, a vehicle, a person) [m, world frame].

    A circle of ``radius`` around ``(x, y)``, or, when ``polygon`` is given (e.g. the rotated box outline of a
    ground-truth object), that polygon; ``radius`` then only describes its size (e.g. its circumradius).
    """

    x: float
    y: float
    radius: float
    label: str = ""
    polygon: tuple[tuple[float, float], ...] | None = None


@dataclass
class TraversabilityMap:
    """Result of :func:`compute_traversability`; every array is ``(ny, nx)``."""

    grid: GridSpec
    cfg: TraversabilityCfg
    elevation: np.ndarray
    """Elevation after hole filling [m] (NaN = unknown)."""
    slope_deg: np.ndarray
    step: np.ndarray
    roughness: np.ndarray
    unknown: np.ndarray
    """No elevation, or too little of the plane-fit window known."""
    lethal_terrain: np.ndarray
    """Lethal because of the terrain (slope, step, roughness) or unknown (when unknown is lethal)."""
    lethal_objects: np.ndarray
    """Inside a known object footprint."""
    lethal_obstacles: np.ndarray
    """Marked as an obstacle by the caller (``obstacles`` of :func:`compute_traversability`; all False without)."""
    lethal: np.ndarray
    """Final obstacle mask: terrain, objects or obstacles, inflated by the robot radius."""
    clearance: np.ndarray
    """Distance from the cell centre to the nearest terrain/object/obstacle-lethal cell centre [m] (inf if none)."""
    cost: np.ndarray
    """Traversal cost per metre (>= 1), ``inf`` where lethal."""
    footprints: list[Footprint] = field(default_factory=list)
    gradient: np.ndarray | None = None
    """Plane-fit gradient ``(dz/dx, dz/dy)``, shape ``(2, ny, nx)`` (NaN = unknown)."""

    # ------------------------------------------------------------------------------------------- direction
    def _cross_term(self, gx, gy, ux, uy) -> np.ndarray:
        """Cross-slope cost for gradients ``(gx, gy)`` and unit directions ``(ux, uy)`` (broadcast)."""
        c = self.cfg
        across = np.abs(np.nan_to_num(gy, nan=0.0) * ux - np.nan_to_num(gx, nan=0.0) * uy)
        deg = np.degrees(np.arctan(across))
        return c.w_cross_slope * np.square(np.clip(deg / max(c.max_slope_deg, 1e-9), 0.0, 1.0))

    def cross_slope_cost(self, ux: float, uy: float) -> np.ndarray:
        """Extra cost per metre of moving in the direction ``(ux, uy)`` (unit vector) through each cell:
        ``w_cross_slope (cross_slope / max_slope)^2``, zero along the fall line; 0 where unknown or without
        :attr:`TraversabilityCfg.w_cross_slope`."""
        if self.cfg.w_cross_slope <= 0.0 or self.gradient is None:
            return np.zeros(self.grid.shape)
        return self._cross_term(self.gradient[0], self.gradient[1], float(ux), float(uy))

    def cross_slope_cost_at(self, xy: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """:meth:`cross_slope_cost` at world points ``xy`` (N, 2) (nearest cell) for unit ``directions`` (N, 2)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if self.cfg.w_cross_slope <= 0.0 or self.gradient is None:
            return np.zeros(len(xy))
        u = np.asarray(directions, dtype=float).reshape(-1, 2)
        gx = self.sample(self.gradient[0], xy)
        gy = self.sample(self.gradient[1], xy)
        return self._cross_term(gx, gy, u[:, 0], u[:, 1])

    # ----------------------------------------------------------------------------------------------- climbing
    @property
    def climb_limited(self) -> bool:
        """True when :attr:`TraversabilityCfg.max_climb_deg` limits climbing below the slope limit."""
        c = self.cfg
        return c.max_climb_deg is not None and c.max_climb_deg < c.max_slope_deg and self.gradient is not None

    def no_climb(self, ux: float, uy: float) -> np.ndarray:
        """Cells where a move in the direction ``(ux, uy)`` (unit vector) is not allowed because it would rise more
        steeply than :attr:`TraversabilityCfg.max_climb_deg`; all False without a climb limit. Unknown gradients
        count as level here (unknown cells are lethal or costed elsewhere)."""
        if not self.climb_limited:
            return np.zeros(self.grid.shape, dtype=bool)
        return self._no_climb(self.gradient[0], self.gradient[1], float(ux), float(uy))

    def no_climb_at(self, xy: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """:meth:`no_climb` at world points ``xy`` (N, 2) (nearest cell) for unit ``directions`` (N, 2)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not self.climb_limited:
            return np.zeros(len(xy), dtype=bool)
        u = np.asarray(directions, dtype=float).reshape(-1, 2)
        gx = self.sample(self.gradient[0], xy)
        gy = self.sample(self.gradient[1], xy)
        return self._no_climb(gx, gy, u[:, 0], u[:, 1])

    def _no_climb(self, gx, gy, ux, uy) -> np.ndarray:
        rise = np.nan_to_num(gx, nan=0.0) * ux + np.nan_to_num(gy, nan=0.0) * uy
        return rise > math.tan(math.radians(self.cfg.max_climb_deg))

    # ---------------------------------------------------------------------------------------------- queries
    def world_to_cell(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell indices ``(iy, ix)`` of world points and a mask of points inside the grid."""
        ix, iy, valid = self.grid.cell_index(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return iy, ix, valid

    def cell_to_world(self, iy: ArrayLike, ix: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """World coordinates of cell centres."""
        res = self.grid.resolution
        return (self.grid.x_min + (np.asarray(ix) + 0.5) * res, self.grid.y_min + (np.asarray(iy) + 0.5) * res)

    def sample(self, layer: np.ndarray, xy: np.ndarray, outside: float = np.nan) -> np.ndarray:
        """Nearest-cell value of ``layer`` at world points ``xy`` (N, 2); ``outside`` beyond the grid."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        iy, ix, valid = self.world_to_cell(xy[:, 0], xy[:, 1])
        out = np.full(len(xy), outside, dtype=float)
        out[valid] = layer[iy[valid], ix[valid]]
        return out

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        """Bilinear elevation at world points (N, 2) (NaN where unknown or outside the grid)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        res = self.grid.resolution
        fx = (xy[:, 0] - self.grid.x_min) / res - 0.5
        fy = (xy[:, 1] - self.grid.y_min) / res - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, self.grid.nx - 1)
        y0 = np.clip(np.floor(fy).astype(int), 0, self.grid.ny - 1)
        x1 = np.clip(x0 + 1, 0, self.grid.nx - 1)
        y1 = np.clip(y0 + 1, 0, self.grid.ny - 1)
        tx = np.clip(fx - x0, 0.0, 1.0)
        ty = np.clip(fy - y0, 0.0, 1.0)
        z = self.elevation
        top = (1 - tx) * z[y0, x0] + tx * z[y0, x1]
        bot = (1 - tx) * z[y1, x0] + tx * z[y1, x1]
        out = (1 - ty) * top + ty * bot
        # fall back to the nearest cell where a bilinear corner is unknown
        bad = ~np.isfinite(out)
        if np.any(bad):
            out[bad] = self.sample(z, xy[bad])
        inside = (xy[:, 0] >= self.grid.x_min) & (xy[:, 0] < self.grid.x_max)
        inside &= (xy[:, 1] >= self.grid.y_min) & (xy[:, 1] < self.grid.y_max)
        out[~inside] = np.nan
        return out

    def free_fraction(self, mask: np.ndarray | None = None) -> float:
        """Fraction of (masked) cells that are not lethal."""
        m = np.ones_like(self.lethal) if mask is None else mask
        return float(np.mean(~self.lethal[m])) if np.any(m) else 0.0

    def summary(self) -> dict:
        """Counts of the lethal causes, for logs and the run summary."""
        n = self.lethal.size
        c = self.cfg
        return {
            "cells": int(n),
            "resolution_m": self.grid.resolution,
            "free_fraction": round(float(np.mean(~self.lethal)), 4),
            "lethal_slope_fraction": round(float(np.mean(self.slope_deg > c.max_slope_deg)), 4),
            "lethal_step_fraction": round(float(np.mean(self.step > c.max_step_m)), 4),
            "lethal_roughness_fraction": round(float(np.mean(self.roughness > c.max_roughness_m)), 4),
            "unknown_fraction": round(float(np.mean(self.unknown)), 4),
            "object_fraction": round(float(np.mean(self.lethal_objects)), 4),
            "surface_obstacle_fraction": round(float(np.mean(self.lethal_obstacles)), 4),
            "num_footprints": len(self.footprints),
        }


# --------------------------------------------------------------------------------------------------- features
def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise minmod: the argument of smaller magnitude when both have the same sign, else 0."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    same = (a * b) > 0
    return np.where(same, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def fill_small_holes(z: np.ndarray, iterations: int = 2, min_neighbors: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Fill isolated NaN cells with the mean of their known 8-neighbours.

    A NaN cell is filled when at least ``min_neighbors`` of its 8 neighbours are known; this repeats
    ``iterations`` times, so only small gaps (a missed ray here and there) close while large unseen areas stay
    unknown.

    Returns:
        ``(filled copy, mask of the cells that were filled)``.
    """
    out = np.array(z, dtype=float, copy=True)
    filled = np.zeros(out.shape, dtype=bool)
    kernel = np.ones((3, 3))
    kernel[1, 1] = 0.0
    for _ in range(max(0, int(iterations))):
        known = np.isfinite(out)
        if known.all():
            break
        vals = np.where(known, out, 0.0)
        s = ndimage.correlate(vals, kernel, mode="constant", cval=0.0)
        n = ndimage.correlate(known.astype(float), kernel, mode="constant", cval=0.0)
        fill = (~known) & (n >= min_neighbors)
        if not fill.any():
            break
        out[fill] = s[fill] / n[fill]
        filled |= fill
    return out, filled


def _disk_offsets(radius_cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = int(radius_cells)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (xx**2 + yy**2) <= (r + 0.5) ** 2
    return disk.astype(float), xx.astype(float), yy.astype(float)


def plane_fit_features(
    z: np.ndarray, resolution: float, radius_m: float, min_valid_fraction: float = 0.6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares plane over a disk window around every cell (NaN cells are left out of the fit).

    Returns:
        ``(slope (rise/run), roughness = RMS residual [m], valid)``; slope and roughness are NaN where fewer than
        ``min_valid_fraction`` of the window cells are known.
    """
    gradient, rough, valid = plane_fit_gradient(z, resolution, radius_m, min_valid_fraction)
    return np.hypot(gradient[0], gradient[1]), rough, valid


def plane_fit_gradient(
    z: np.ndarray,
    resolution: float,
    radius_m: float,
    min_valid_fraction: float = 0.6,
    *,
    z_ref: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`plane_fit_features` with the plane's gradient instead of its slope.

    Args:
        z_ref: Height the fit is centred on [m], for numerical conditioning only (default: the mean of the known
            heights). A window of a larger map passes the larger map's value, so that it gets the same numbers.

    Returns:
        ``(gradient (2, ny, nx) = (dz/dx, dz/dy), roughness = RMS residual [m], valid)``; NaN where fewer than
        ``min_valid_fraction`` of the window cells are known.
    """
    r = max(1, int(round(radius_m / resolution)))
    w, ox, oy = _disk_offsets(r)
    ox = ox * resolution
    oy = oy * resolution
    known = np.isfinite(z)
    m = known.astype(float)
    # centre the heights for conditioning (the fit is translation invariant in z)
    z0 = float(z_ref) if z_ref is not None else (float(np.nanmean(z)) if known.any() else 0.0)
    zz = np.where(known, z - z0, 0.0)

    def corr(img, kern):
        return ndimage.correlate(img, kern, mode="constant", cval=0.0)

    s0 = corr(m, w)
    sx = corr(m, w * ox)
    sy = corr(m, w * oy)
    sxx = corr(m, w * ox * ox)
    syy = corr(m, w * oy * oy)
    sxy = corr(m, w * ox * oy)
    sz = corr(zz, w)
    sxz = corr(zz, w * ox)
    syz = corr(zz, w * oy)
    szz = corr(zz * zz, w)

    valid = known & (s0 >= max(3.0, min_valid_fraction * w.sum()))
    shape = z.shape
    gradient = np.full((2, *shape), np.nan)
    rough = np.full(shape, np.nan)
    if valid.any():
        idx = np.nonzero(valid)
        a = np.empty((len(idx[0]), 3, 3))
        a[:, 0, 0], a[:, 0, 1], a[:, 0, 2] = s0[idx], sx[idx], sy[idx]
        a[:, 1, 0], a[:, 1, 1], a[:, 1, 2] = sx[idx], sxx[idx], sxy[idx]
        a[:, 2, 0], a[:, 2, 1], a[:, 2, 2] = sy[idx], sxy[idx], syy[idx]
        b = np.stack([sz[idx], sxz[idx], syz[idx]], axis=1)
        # a tiny relative ridge keeps collinear windows (e.g. a one-cell-wide strip of known cells) solvable
        diag = np.einsum("nii->ni", a)
        ridge = 1e-10 * np.maximum(diag, 1e-12)
        a_r = a + ridge[:, :, None] * np.eye(3)[None]
        theta = np.linalg.solve(a_r, b[..., None])[..., 0]
        # residual sum of squares of that plane, sum w (z - theta . phi)^2 = Szz - 2 theta.b + theta' A theta (exact
        # for any theta, so the ridge only enters at second order)
        rss = szz[idx] - 2.0 * np.einsum("ij,ij->i", theta, b) + np.einsum("ni,nij,nj->n", theta, a, theta)
        gradient[0][idx] = theta[:, 1]
        gradient[1][idx] = theta[:, 2]
        rough[idx] = np.sqrt(np.maximum(rss, 0.0) / s0[idx])
    return gradient, rough, valid


def step_height(z: np.ndarray, resolution: float, radius_m: float) -> np.ndarray:
    """Largest slope-corrected height jump from each cell to the cells up to ``radius_m`` away along each axis [m].

    ``step = max_j |z_j - z_i - g_i . (p_j - p_i)|`` over the square window of half-size
    ``max(1, round(radius_m / resolution))`` cells, where ``g_i`` is the minmod gradient at cell ``i``. A plane
    gives 0 everywhere; a ledge of height ``h`` gives ``h`` on the cells next to its edge. Unknown neighbours are
    ignored; cells that are unknown themselves get NaN.
    """
    ny, nx = z.shape
    zp = np.pad(np.asarray(z, dtype=float), 1, constant_values=np.nan)
    fx = zp[1:-1, 2:] - zp[1:-1, 1:-1]
    bx = zp[1:-1, 1:-1] - zp[1:-1, :-2]
    fy = zp[2:, 1:-1] - zp[1:-1, 1:-1]
    by = zp[1:-1, 1:-1] - zp[:-2, 1:-1]
    gx = minmod(np.nan_to_num(fx), np.nan_to_num(bx))  # per cell (height change per cell step)
    gy = minmod(np.nan_to_num(fy), np.nan_to_num(by))
    r = max(1, int(round(radius_m / resolution)))
    zr = np.pad(np.asarray(z, dtype=float), r, constant_values=np.nan)
    step = np.zeros((ny, nx))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            zn = zr[r + dy : r + dy + ny, r + dx : r + dx + nx]
            resid = np.abs(zn - (z + gx * dx + gy * dy))
            step = np.fmax(step, np.nan_to_num(resid, nan=0.0))
    step[~np.isfinite(z)] = np.nan
    return step


def points_in_polygon(px: np.ndarray, py: np.ndarray, polygon: ArrayLike) -> np.ndarray:
    """Even-odd rule point-in-polygon test for arrays of points (broadcast shapes)."""
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    inside = np.zeros(np.broadcast(px, py).shape, dtype=bool)
    xj, yj = poly[-1]
    for xi, yi in poly:
        crosses = (yi > py) != (yj > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (xj - xi) * (py - yi) / (yj - yi) + xi
        inside ^= crosses & (px < x_cross)
        xj, yj = xi, yi
    return inside


def _rasterize_polygon(mask: np.ndarray, grid: GridSpec, polygon: ArrayLike) -> None:
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    xs, ys = grid.cell_centers()
    res = grid.resolution
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    ix0 = max(0, int(math.floor((lo[0] - grid.x_min) / res)))
    ix1 = min(grid.nx, int(math.ceil((hi[0] - grid.x_min) / res)) + 1)
    iy0 = max(0, int(math.floor((lo[1] - grid.y_min) / res)))
    iy1 = min(grid.ny, int(math.ceil((hi[1] - grid.y_min) / res)) + 1)
    if ix0 < ix1 and iy0 < iy1:
        mask[iy0:iy1, ix0:ix1] |= points_in_polygon(xs[ix0:ix1][None, :], ys[iy0:iy1][:, None], poly)
    # thin or small polygons still block the cells their outline passes through
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=False):
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / (0.5 * res))) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts = a + t * (b - a)
        ix, iy, ok = grid.cell_index(pts[:, 0], pts[:, 1])
        mask[iy[ok], ix[ok]] = True


def rasterize_footprints(grid: GridSpec, footprints: Iterable[Footprint]) -> np.ndarray:
    """Boolean ``(ny, nx)`` mask of the cells covered by the footprints (circle: cell centre inside the circle;
    polygon: cell centre inside the polygon, plus every cell its outline passes through)."""
    mask = np.zeros(grid.shape, dtype=bool)
    xs, ys = grid.cell_centers()
    res = grid.resolution
    for fp in footprints:
        if getattr(fp, "polygon", None) is not None and len(fp.polygon) >= 3:
            _rasterize_polygon(mask, grid, fp.polygon)
            continue
        if not (np.isfinite(fp.x) and np.isfinite(fp.y)) or fp.radius <= 0:
            continue
        r = float(fp.radius)
        ix0 = max(0, int(math.floor((fp.x - r - grid.x_min) / res)))
        ix1 = min(grid.nx, int(math.ceil((fp.x + r - grid.x_min) / res)) + 1)
        iy0 = max(0, int(math.floor((fp.y - r - grid.y_min) / res)))
        iy1 = min(grid.ny, int(math.ceil((fp.y + r - grid.y_min) / res)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        dx = xs[ix0:ix1][None, :] - fp.x
        dy = ys[iy0:iy1][:, None] - fp.y
        inside = dx * dx + dy * dy <= r * r
        # a footprint smaller than a cell still blocks the cell it sits in
        if not inside.any():
            cx = int(np.clip(math.floor((fp.x - grid.x_min) / res), 0, grid.nx - 1))
            cy = int(np.clip(math.floor((fp.y - grid.y_min) / res), 0, grid.ny - 1))
            mask[cy, cx] = True
        mask[iy0:iy1, ix0:ix1] |= inside
    return mask


# ------------------------------------------------------------------------------------------- terrain layers
@dataclass
class TerrainLayers:
    """The per-cell terrain part of a traversability map (:func:`terrain_layers`); arrays are ``(ny, nx)``."""

    elevation: np.ndarray
    """Elevation after hole filling [m] (NaN = unknown)."""
    gradient: np.ndarray
    """Plane-fit gradient ``(dz/dx, dz/dy)``, shape ``(2, ny, nx)``."""
    slope_deg: np.ndarray
    step: np.ndarray
    roughness: np.ndarray
    unknown: np.ndarray
    lethal: np.ndarray
    """Over a limit, or unknown when unknown is lethal (:attr:`TraversabilityMap.lethal_terrain`)."""


def terrain_layers(
    elevation: np.ndarray, resolution: float, cfg: TraversabilityCfg, *, z_ref: float | None = None
) -> TerrainLayers:
    """Hole filling, plane fit, step and the terrain limits of every cell: the part of
    :func:`compute_traversability` that depends on the elevation alone.

    A cell's layers depend on the elevation up to :func:`terrain_reach_cells` cells away along each axis, so they
    can be computed in a window of a larger map. ``z_ref`` (see :func:`plane_fit_gradient`) is then the larger
    map's, and the window gives the same numbers as the whole map wherever its cells are that far from its edge.
    """
    z, _ = fill_small_holes(np.asarray(elevation, dtype=float), cfg.fill_holes_iterations, cfg.fill_holes_min_neighbors)
    gradient, rough, fit_valid = plane_fit_gradient(
        z, resolution, cfg.footprint_radius_m, cfg.min_valid_fraction, z_ref=z_ref
    )
    step = step_height(z, resolution, cfg.step_radius_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gradient[0], gradient[1])))
    unknown = ~np.isfinite(z) | ~fit_valid
    with np.errstate(invalid="ignore"):
        bad = (
            (np.nan_to_num(slope_deg, nan=0.0) > cfg.max_slope_deg)
            | (np.nan_to_num(step, nan=0.0) > cfg.max_step_m)
            | (np.nan_to_num(rough, nan=0.0) > cfg.max_roughness_m)
        )
    lethal = bad | (unknown if cfg.unknown_is_lethal else np.zeros_like(bad))
    return TerrainLayers(z, gradient, slope_deg, step, rough, unknown, lethal)


def terrain_reach_cells(resolution: float, cfg: TraversabilityCfg) -> int:
    """How far a change of one elevation cell reaches into :func:`terrain_layers`, in cells along each axis: one
    cell per hole-filling iteration, then the larger of the plane-fit disk and the step window."""
    r_fit = max(1, int(round(cfg.footprint_radius_m / resolution)))
    r_step = max(1, int(round(cfg.step_radius_m / resolution)))
    return max(0, int(cfg.fill_holes_iterations)) + max(r_fit, r_step)


def traversal_cost(
    slope_deg: np.ndarray,
    step: np.ndarray,
    roughness: np.ndarray,
    unknown: np.ndarray,
    clearance: np.ndarray,
    lethal: np.ndarray,
    cfg: TraversabilityCfg,
) -> np.ndarray:
    """Cost per metre of every cell (see the module docstring); ``inf`` where ``lethal``. Arrays of any one shape."""

    def term(v, limit):
        return np.square(np.clip(np.nan_to_num(v, nan=0.0) / max(limit, 1e-9), 0.0, 1.0))

    cost = 1.0 + cfg.w_slope * term(slope_deg, cfg.max_slope_deg)
    cost += cfg.w_step * term(step, cfg.max_step_m)
    cost += cfg.w_roughness * term(roughness, cfg.max_roughness_m)
    if cfg.inflation_buffer_m > 0:
        band = 1.0 - (clearance - cfg.robot_radius_m) / cfg.inflation_buffer_m
        cost += cfg.w_inflation * np.square(np.clip(np.nan_to_num(band, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))
    if not cfg.unknown_is_lethal:
        cost += np.where(unknown, cfg.unknown_cost, 0.0)
    cost[lethal] = np.inf
    return cost


def _obstacle_mask(obstacles: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """The caller's obstacle cells, checked: a boolean mask of the grid's shape (all False for None)."""
    if obstacles is None:
        return np.zeros(shape, dtype=bool)
    mask = np.asarray(obstacles)
    if mask.dtype != bool or mask.shape != shape:
        raise ValueError(f"obstacles must be a boolean mask of the grid's shape {shape}, got {mask.dtype} {mask.shape}")
    return mask


def _clearance(core: np.ndarray, resolution: float) -> np.ndarray:
    """Distance from every cell centre to the nearest ``core`` cell centre [m] (inf without one)."""
    return ndimage.distance_transform_edt(~core) * resolution if core.any() else np.full(core.shape, np.inf)


# ----------------------------------------------------------------------------------------------------- main
def compute_traversability(
    elevation: np.ndarray,
    grid: GridSpec,
    cfg: TraversabilityCfg | None = None,
    footprints: Iterable[Footprint] = (),
    obstacles: np.ndarray | None = None,
    *,
    z_ref: float | None = None,
) -> TraversabilityMap:
    """Slope / step / roughness costs, unknown cells, object footprints and obstacle cells -> inflated cost map.

    Args:
        elevation: ``(ny, nx)`` heights [m], NaN where unknown.
        grid: Grid of ``elevation`` (cell size, origin).
        cfg: Limits and weights (default: :class:`TraversabilityCfg`).
        footprints: Known obstacles (:class:`Footprint`), e.g. from
            :func:`drone_lab.teaming.inputs.footprints_from_pins`.
        obstacles: Extra no-go cells, a boolean ``(ny, nx)`` mask (e.g. what the drone's camera saw standing on
            the terrain, :func:`drone_lab.teaming.inputs.surface_obstacles`); inflated by the robot radius like the
            terrain and the footprints. ``None``: no extra cells.
        z_ref: Height the plane fits are centred on (numerical conditioning only, see :func:`plane_fit_gradient`;
            default: the mean of the known heights after hole filling).
    """
    cfg = cfg or TraversabilityCfg()
    z = np.asarray(elevation, dtype=float)
    if z.shape != grid.shape:
        raise ValueError(f"elevation shape {z.shape} does not match the grid {grid.shape}")
    lethal_obstacles = _obstacle_mask(obstacles, grid.shape)
    terrain = terrain_layers(z, grid.resolution, cfg, z_ref=z_ref)
    footprints = list(footprints)
    lethal_objects = rasterize_footprints(grid, footprints)
    core = terrain.lethal | lethal_objects | lethal_obstacles
    clearance = _clearance(core, grid.resolution)
    lethal = core | (clearance < cfg.robot_radius_m)
    cost = traversal_cost(terrain.slope_deg, terrain.step, terrain.roughness, terrain.unknown, clearance, lethal, cfg)
    return TraversabilityMap(
        grid=grid,
        cfg=cfg,
        elevation=terrain.elevation,
        slope_deg=terrain.slope_deg,
        step=terrain.step,
        roughness=terrain.roughness,
        unknown=terrain.unknown,
        lethal_terrain=terrain.lethal,
        lethal_objects=lethal_objects,
        lethal_obstacles=lethal_obstacles,
        lethal=lethal,
        clearance=clearance,
        cost=cost,
        footprints=footprints,
        gradient=terrain.gradient,
    )


# ------------------------------------------------------------------------------------------- incremental
def _bounding_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """``(iy0, iy1, ix0, ix1)`` (ends exclusive) of the set cells of a non-empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _grown(box: tuple[int, int, int, int], cells: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """``box`` grown by ``cells`` on every side, clipped to the grid."""
    iy0, iy1, ix0, ix1 = box
    return max(0, iy0 - cells), min(shape[0], iy1 + cells), max(0, ix0 - cells), min(shape[1], ix1 + cells)


def _union(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    return min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes)


class IncrementalTraversability:
    """A traversability map kept up to date while its elevation and obstacle cells change a few at a time.

    The robot's own sensor changes the map around the robot only. :meth:`update` takes the new inputs, finds the
    cells that changed and recomputes the terrain features (:func:`terrain_layers`) in a window around them only:
    a change reaches :func:`terrain_reach_cells` cells into the features, so the window spans the changed cells
    grown by twice that (the features of the outer cells need their own neighbours) and only its inner part, the
    changed cells grown once, is copied back. The clearance is a distance transform of the whole grid (cheap,
    and a new obstacle changes it up to the next one), the cost is recomputed wherever a feature, the obstacles
    or the clearance changed. The result equals :func:`compute_traversability` on the same inputs (with this map's
    :attr:`z_ref`; the tests check it).

    :attr:`map` is updated in place, so a planner or route check that holds it sees every update.
    """

    def __init__(
        self,
        elevation: np.ndarray,
        grid: GridSpec,
        cfg: TraversabilityCfg | None = None,
        footprints: Iterable[Footprint] = (),
        obstacles: np.ndarray | None = None,
    ):
        cfg = cfg or TraversabilityCfg()
        self.elevation = np.array(elevation, dtype=float)
        """The elevation the map was computed from [m] (NaN = unknown)."""
        if self.elevation.shape != grid.shape:
            raise ValueError(f"elevation shape {self.elevation.shape} does not match the grid {grid.shape}")
        filled, _ = fill_small_holes(self.elevation, cfg.fill_holes_iterations, cfg.fill_holes_min_neighbors)
        self.z_ref = float(np.nanmean(filled)) if np.isfinite(filled).any() else 0.0
        """Height every plane fit is centred on: the default of :func:`compute_traversability` for the first map,
        kept for every update so that a window gives the numbers of the whole grid."""
        obstacle_cells = _obstacle_mask(obstacles, grid.shape).copy()
        self.map = compute_traversability(self.elevation, grid, cfg, footprints, obstacle_cells, z_ref=self.z_ref)
        """The current map (updated in place)."""
        self.reach = terrain_reach_cells(grid.resolution, cfg)
        """How far a changed elevation cell reaches into the terrain features [cells]."""
        self.updates = 0
        """Number of updates that changed something."""

    def update(
        self,
        elevation: np.ndarray | None = None,
        obstacles: np.ndarray | None = None,
        *,
        tolerance_m: float = 0.0,
    ) -> tuple[int, int, int, int] | None:
        """Bring the map up to date with new inputs: full ``(ny, nx)`` arrays like those of the constructor (None
        keeps that input as it is).

        An elevation cell counts as changed when it becomes known or unknown, or moves by more than
        ``tolerance_m``; a cell that moved less keeps the height the map has (:attr:`elevation`), so the map stays
        within the tolerance of the inputs and small wobbles of a measured height cost nothing.

        Returns:
            The box ``(iy0, iy1, ix0, ix1)`` (ends exclusive) of the cells whose cost may have changed, or None when
            nothing changed.
        """
        m = self.map
        cfg, shape, res = m.cfg, m.grid.shape, m.grid.resolution
        boxes = []
        if elevation is not None:
            z = np.asarray(elevation, dtype=float)
            if z.shape != shape:
                raise ValueError(f"elevation shape {z.shape} does not match the grid {shape}")
            known, was_known = np.isfinite(z), np.isfinite(self.elevation)
            with np.errstate(invalid="ignore"):
                moved = np.abs(z - self.elevation) > tolerance_m
            changed = (known != was_known) | (known & was_known & moved)
            if changed.any():
                self.elevation[changed] = z[changed]
                box = _bounding_box(changed)
                inner = _grown(box, self.reach, shape)
                outer = _grown(box, 2 * self.reach, shape)
                window = np.s_[outer[0] : outer[1], outer[2] : outer[3]]
                part = np.s_[inner[0] - outer[0] : inner[1] - outer[0], inner[2] - outer[2] : inner[3] - outer[2]]
                cells = np.s_[inner[0] : inner[1], inner[2] : inner[3]]
                layers = terrain_layers(self.elevation[window], res, cfg, z_ref=self.z_ref)
                m.elevation[cells] = layers.elevation[part]
                m.gradient[(slice(None), *cells)] = layers.gradient[(slice(None), *part)]
                m.slope_deg[cells] = layers.slope_deg[part]
                m.step[cells] = layers.step[part]
                m.roughness[cells] = layers.roughness[part]
                m.unknown[cells] = layers.unknown[part]
                m.lethal_terrain[cells] = layers.lethal[part]
                boxes.append(inner)
        if obstacles is not None:
            mask = _obstacle_mask(obstacles, shape)
            changed = mask != m.lethal_obstacles
            if changed.any():
                m.lethal_obstacles[changed] = mask[changed]
                boxes.append(_bounding_box(changed))
        if not boxes:
            return None
        core = m.lethal_terrain | m.lethal_objects | m.lethal_obstacles
        clearance = _clearance(core, res)
        changed = clearance != m.clearance
        if changed.any():
            boxes.append(_bounding_box(changed))
        m.clearance = clearance
        m.lethal[:] = core | (clearance < cfg.robot_radius_m)
        box = _union(boxes)
        cells = np.s_[box[0] : box[1], box[2] : box[3]]
        m.cost[cells] = traversal_cost(
            m.slope_deg[cells],
            m.step[cells],
            m.roughness[cells],
            m.unknown[cells],
            clearance[cells],
            m.lethal[cells],
            cfg,
        )
        self.updates += 1
        return box
