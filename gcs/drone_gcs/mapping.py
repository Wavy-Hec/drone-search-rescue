"""The maps the station builds while the drone flies: heights from ray hits and colours from camera pixels.

Map arrays have shape ``(ny, nx)``. Row 0 is the southern edge, column 0 the western one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .geometry import PinholeCamera

Z_LIMIT = 1e4  # ray hits higher or lower than this are ignored [m]
MAX_DEPTH = 1000.0  # camera depth beyond this is ignored [m]
MIN_VIEW_QUALITY = 0.25  # flattest view that still colours a cell: cosine of the angle to straight down
RAY_ITERATIONS = 8


def area_tuple(area: dict | Sequence[float]) -> tuple[float, float, float, float]:
    """``(x_min, x_max, y_min, y_max)`` from a dict with those keys or from four numbers."""
    if isinstance(area, dict):
        area = [area[k] for k in ("x_min", "x_max", "y_min", "y_max")]
    x_min, x_max, y_min, y_max = (float(v) for v in area)
    return x_min, x_max, y_min, y_max


@dataclass(frozen=True)
class GridSpec:
    """Regular xy grid. Cell ``(iy, ix)`` starts at ``(x_min + ix * resolution, y_min + iy * resolution)``."""

    x_min: float
    y_min: float
    resolution: float
    nx: int
    ny: int

    @classmethod
    def from_bounds(cls, x_min: float, x_max: float, y_min: float, y_max: float, resolution: float) -> GridSpec:
        """The smallest grid that covers the bounds, starting at their minimum corner."""
        if resolution <= 0:
            raise ValueError("resolution must be > 0")
        nx = max(1, int(math.ceil((x_max - x_min) / resolution - 1e-9)))
        ny = max(1, int(math.ceil((y_max - y_min) / resolution - 1e-9)))
        return cls(float(x_min), float(y_min), float(resolution), nx, ny)

    @classmethod
    def from_dict(cls, d: dict) -> GridSpec:
        return cls(float(d["x_min"]), float(d["y_min"]), float(d["resolution"]), int(d["nx"]), int(d["ny"]))

    def to_dict(self) -> dict:
        return {"x_min": self.x_min, "y_min": self.y_min, "resolution": self.resolution, "nx": self.nx, "ny": self.ny}

    @property
    def x_max(self) -> float:
        return self.x_min + self.nx * self.resolution

    @property
    def y_max(self) -> float:
        return self.y_min + self.ny * self.resolution

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def size(self) -> int:
        return self.nx * self.ny

    def subdivided(self, k: int) -> GridSpec:
        """The same bounds with ``k`` times finer cells."""
        return GridSpec(self.x_min, self.y_min, self.resolution / k, self.nx * k, self.ny * k)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """x of the columns and y of the rows."""
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.resolution
        ys = self.y_min + (np.arange(self.ny) + 0.5) * self.resolution
        return xs, ys

    def cell_index(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ix, iy, inside)`` of points. The indices are only valid where ``inside`` is True."""
        ix = np.floor((np.asarray(x, dtype=np.float64) - self.x_min) / self.resolution).astype(np.int64)
        iy = np.floor((np.asarray(y, dtype=np.float64) - self.y_min) / self.resolution).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, inside

    def flat_index(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Like :meth:`cell_index`, with the index into the flattened map."""
        ix, iy, inside = self.cell_index(x, y)
        return iy * self.nx + ix, inside

    def area_mask(self, area: dict | Sequence[float]) -> np.ndarray:
        """Cells with their centre inside the area."""
        x0, x1, y0, y1 = area_tuple(area)
        xs, ys = self.cell_centers()
        return ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]


def _covered_fraction(cells: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None:
        return float(cells.mean())
    n = int(mask.sum())
    return float((cells & mask).sum() / n) if n else 0.0


class ElevationMap:
    """Mean, highest and lowest height measured in each cell. Cells without a hit are unknown (NaN)."""

    def __init__(self, grid: GridSpec):
        self.grid = grid
        self.count = np.zeros(grid.shape, np.int32)
        self.sum = np.zeros(grid.shape, np.float64)
        self.zmax = np.full(grid.shape, -np.inf, np.float32)
        self.zmin = np.full(grid.shape, np.inf, np.float32)
        self.version = 0  # counts the changes, for caches
        self.n_points = 0

    def add_points(self, points: ArrayLike, valid: ArrayLike | None = None) -> int:
        """Add world points (N, 3) [m] and return how many were used: finite, ``valid`` and inside the grid."""
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ok = np.isfinite(P).all(axis=1) & (np.abs(P[:, 2]) <= Z_LIMIT)
        if valid is not None:
            ok &= np.asarray(valid, dtype=bool).reshape(-1)
        P = P[ok]
        idx, inside = self.grid.flat_index(P[:, 0], P[:, 1])
        idx, z = idx[inside], P[inside, 2]
        if not idx.size:
            return 0
        cells, inv = np.unique(idx, return_inverse=True)
        self.count.reshape(-1)[cells] += np.bincount(inv).astype(np.int32)
        self.sum.reshape(-1)[cells] += np.bincount(inv, weights=z)
        z32 = z.astype(np.float32)
        np.maximum.at(self.zmax.reshape(-1), idx, z32)
        np.minimum.at(self.zmin.reshape(-1), idx, z32)
        self.version += 1
        self.n_points += int(idx.size)
        return int(idx.size)

    @property
    def known(self) -> np.ndarray:
        return self.count > 0

    def mean(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            m = self.sum / self.count
        m[self.count == 0] = np.nan
        return m.astype(np.float32)

    def max(self) -> np.ndarray:
        return np.where(self.known, self.zmax, np.nan).astype(np.float32)

    def min(self) -> np.ndarray:
        return np.where(self.known, self.zmin, np.nan).astype(np.float32)

    def layer(self, stat: str) -> np.ndarray:
        """``"mean"``, ``"max"`` or ``"min"`` of every cell."""
        return getattr(self, stat)()

    def coverage(self, mask: np.ndarray | None = None) -> float:
        """Fraction of the known cells, among those in ``mask`` if given."""
        return _covered_fraction(self.known, mask)

    def heights_at(self, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Mean height of the cell under each point (NaN where unknown or outside the grid)."""
        x = np.asarray(x, dtype=np.float64)
        ix, iy, inside = self.grid.cell_index(x, y)
        out = np.full(x.shape, np.nan, np.float64)
        ix, iy = ix[inside], iy[inside]
        n = self.count[iy, ix]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[inside] = np.where(n > 0, self.sum[iy, ix] / n, np.nan)
        return out

    def height_at(self, x: float, y: float, radius: float = 0.0) -> float:
        """Mean of all hits within about ``radius`` [m] of a point (a square of cells), NaN without any."""
        g = self.grid
        r = int(math.ceil(radius / g.resolution))
        ix, iy, _ = g.cell_index(x, y)
        x0, x1 = max(0, int(ix) - r), min(g.nx, int(ix) + r + 1)
        y0, y1 = max(0, int(iy) - r), min(g.ny, int(iy) + r + 1)
        if x0 >= x1 or y0 >= y1:
            return float("nan")
        n = self.count[y0:y1, x0:x1]
        if not np.any(n):
            return float("nan")
        return float(self.sum[y0:y1, x0:x1][n > 0].sum() / n[n > 0].sum())

    def ground_estimate(self, default: float = 0.0) -> float:
        """Median height of the known cells, or ``default`` for an empty map."""
        known = self.known
        if not np.any(known):
            return float(default)
        return float(np.median(self.sum[known] / self.count[known]))


def intersect_rays_with_map(
    origin: ArrayLike, rays: ArrayLike, elevation: ElevationMap | None = None, ground_z: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """World points (N, 3) where rays (N, 3) meet the elevation map, and the mask of the rays that point down.

    Unknown cells count as the plane ``z = ground_z``. Fixed-point iteration on the ray length, starting from that
    plane, which is accurate for steep views of smooth ground.
    """
    d = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    o = np.broadcast_to(np.asarray(origin, dtype=np.float64).reshape(-1, 3), d.shape)
    dz = d[:, 2]
    ok = dz < -1e-9
    safe_dz = np.where(ok, dz, -1.0)
    t = (ground_z - o[:, 2]) / safe_dz
    ok &= t > 0
    t = np.where(ok, t, 0.0)
    if elevation is not None and ok.any():
        for i in range(RAY_ITERATIONS):
            p = o + t[:, None] * d
            h = elevation.heights_at(p[:, 0], p[:, 1])
            h = np.where(np.isfinite(h), h, ground_z)
            t_new = (h - o[:, 2]) / safe_dz
            t_new = np.where(ok & (t_new > 0), t_new, t)
            if i >= 3:  # damp the oscillation at height steps
                t_new = 0.5 * (t + t_new)
            converged = np.max(np.abs(t_new - t)) < 1e-3
            t = t_new
            if converged:
                break
    return o + t[:, None] * d, ok


class Orthomosaic:
    """Photo map: one RGB colour per cell from the camera pixels that hit it.

    ``mode`` says which pixel wins: ``"nadir"`` the view closest to straight down, ``"latest"`` the newest,
    ``"blend"`` a weighted mean of all.
    """

    MODES = ("nadir", "latest", "blend")

    def __init__(self, grid: GridSpec, mode: str = "nadir"):
        if mode not in self.MODES:
            raise ValueError(f"unknown mosaic mode {mode!r} (choose from {self.MODES})")
        self.grid = grid
        self.mode = mode
        self.rgb = np.zeros((*grid.shape, 3), np.uint8)
        self.filled = np.zeros(grid.shape, bool)
        self.quality = np.full(grid.shape, -1.0, np.float32)
        if mode == "blend":
            self._weighted_rgb = np.zeros((grid.size, 3), np.float64)
            self._weight = np.zeros(grid.size, np.float64)
        self.version = 0  # counts the changes, for caches
        self.n_frames = 0

    def add_samples(self, x: ArrayLike, y: ArrayLike, colors: ArrayLike, quality: ArrayLike) -> int:
        """Colour the cells at x, y [m] with RGB (N, 3). ``quality`` in (0, 1] is 1 for a view straight down.
        Returns the number of samples used."""
        idx, inside = self.grid.flat_index(x, y)
        if not np.any(inside):
            return 0
        idx = idx[inside]
        col = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)[inside]
        q = np.asarray(quality, dtype=np.float32).reshape(-1)[inside]
        flat_rgb = self.rgb.reshape(-1, 3)
        flat_q = self.quality.reshape(-1)
        if self.mode == "latest":
            flat_rgb[idx] = col
            flat_q[idx] = q
        elif self.mode == "nadir":
            order = np.argsort(q, kind="stable")  # ascending: the best sample of a cell is written last
            idx, col, q = idx[order], col[order], q[order]
            better = q >= flat_q[idx] - 0.02  # near-equal newer views may replace older ones
            idx, col, q = idx[better], col[better], q[better]
            flat_rgb[idx] = col
            flat_q[idx] = q
        else:
            cells, inv = np.unique(idx, return_inverse=True)
            w = q.astype(np.float64) ** 2
            for c in range(3):
                self._weighted_rgb[cells, c] += np.bincount(inv, weights=w * col[:, c])
            self._weight[cells] += np.bincount(inv, weights=w)
            mean = self._weighted_rgb[cells] / self._weight[cells, None]
            flat_rgb[cells] = np.clip(mean, 0, 255).astype(np.uint8)
            np.maximum.at(flat_q, idx, q)
        self.filled.reshape(-1)[idx] = True
        self.version += 1
        return int(idx.size)

    def coverage(self, mask: np.ndarray | None = None) -> float:
        """Fraction of the cells with a colour, among those in ``mask`` if given."""
        return _covered_fraction(self.filled, mask)

    def add_camera_frame(
        self,
        cam: PinholeCamera,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        elevation: ElevationMap | None = None,
        ground_z: float = 0.0,
        min_range: float = 0.5,
    ) -> tuple[int, np.ndarray]:
        """Put a camera frame on the map; returns the number of samples used and the world points (M, 3) seen.

        ``depth`` [m] is the distance to the image plane. Without it the pixel rays are intersected with
        ``elevation``. Depth under ``min_range`` is the drone itself (legs, propellers).
        """
        stride = self._pixel_stride(cam, depth, ground_z, min_range)
        us, vs = np.meshgrid(np.arange(stride // 2, rgb.shape[1], stride), np.arange(stride // 2, rgb.shape[0], stride))
        u, v = us.ravel(), vs.ravel()
        rays = cam.rays(u, v)
        if depth is not None:
            d = np.asarray(depth, dtype=np.float64)[v, u]
            ok = (d > min_range) & (d < MAX_DEPTH)
            P = cam.t + np.where(ok, d, 0.0)[:, None] * rays
        else:
            P, ok = intersect_rays_with_map(cam.t, rays, elevation, ground_z)
        q = -rays[:, 2] / np.linalg.norm(rays, axis=1)
        ok &= q > MIN_VIEW_QUALITY
        if not np.any(ok):
            return 0, np.zeros((0, 3))
        n = self.add_samples(P[ok, 0], P[ok, 1], np.asarray(rgb)[v[ok], u[ok]], q[ok])
        self.n_frames += 1
        return n, P[ok]

    def _pixel_stride(self, cam: PinholeCamera, depth: np.ndarray | None, ground_z: float, min_range: float) -> int:
        """Step between the pixels to use, so that their points are about half a cell apart."""
        distance = float("nan")
        if depth is not None:
            h, w = depth.shape
            centre = depth[h // 2 - 2 : h // 2 + 3, w // 2 - 2 : w // 2 + 3]
            centre = centre[np.isfinite(centre) & (centre > min_range)]
            if centre.size:
                distance = float(np.median(centre))
        if math.isnan(distance):
            cos_tilt = max(0.2, math.cos(math.radians(cam.nadir_angle_deg())))
            distance = max(0.5, (cam.t[2] - ground_z) / cos_tilt)
        pixel_size = distance / max(cam.fx, 1e-6)  # on the ground [m]
        return int(np.clip(math.floor(0.5 * self.grid.resolution / max(pixel_size, 1e-9)), 1, 32))
