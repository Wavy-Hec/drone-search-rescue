"""Height map from ray hits, and the true heights from the terrain mesh to compare it with (numpy only).

Maps are arrays (ny, nx): row ``iy`` is the y index, column ``ix`` the x index. Cells without a value are NaN.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np

from .paths import Area

REDUCERS = ("median", "mean", "max", "min")


@dataclass(frozen=True)
class GridSpec:
    """Regular xy grid. Cell ``(iy, ix)`` spans ``[x_min + ix*res, x_min + (ix+1)*res)`` (same for y)."""

    x_min: float
    y_min: float
    resolution: float
    nx: int
    ny: int

    @classmethod
    def from_bounds(cls, x_min: float, x_max: float, y_min: float, y_max: float, resolution: float) -> GridSpec:
        """Smallest grid that covers the bounds and starts at their minimum corner."""
        if resolution <= 0:
            raise ValueError("resolution must be > 0")
        nx = max(1, int(math.ceil((x_max - x_min) / resolution - 1e-9)))
        ny = max(1, int(math.ceil((y_max - y_min) / resolution - 1e-9)))
        return cls(float(x_min), float(y_min), float(resolution), nx, ny)

    @classmethod
    def from_area(cls, area: Area, resolution: float, padding: float = 0.0) -> GridSpec:
        """Grid over ``area`` grown by ``padding`` on each side."""
        return cls.from_bounds(
            area.x_min - padding, area.x_max + padding, area.y_min - padding, area.y_max + padding, resolution
        )

    @classmethod
    def for_survey(cls, area: Area, resolution: float, ray_spacing: float = 0.25) -> GridSpec:
        """Grid over ``area`` whose cell edges lie midway between the rows of mapping rays.

        The survey lines run at round distances from the edge of the area, so the ray rows do too. A grid that
        starts at that edge has every row exactly on a cell border, which shifts the map by half a cell. Keep
        ``resolution`` a multiple of ``ray_spacing``.
        """
        return cls.from_area(area, resolution, padding=0.5 * ray_spacing)

    @property
    def x_max(self) -> float:
        return self.x_min + self.nx * self.resolution

    @property
    def y_max(self) -> float:
        return self.y_min + self.ny * self.resolution

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)``."""
        return (self.ny, self.nx)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` for ``imshow(..., origin="lower")``."""
        return (self.x_min, self.x_max, self.y_min, self.y_max)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Centre coordinates ``(xs (nx,), ys (ny,))``."""
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.resolution
        ys = self.y_min + (np.arange(self.ny) + 0.5) * self.resolution
        return xs, ys

    def cell_index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ix, iy, inside)`` of points; the indices only mean something where ``inside`` is True."""
        ix = np.floor((np.asarray(x) - self.x_min) / self.resolution).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.y_min) / self.resolution).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, inside

    def area_mask(self, area: Area) -> np.ndarray:
        """Boolean (ny, nx) mask of the cells whose centre lies inside ``area``."""
        xs, ys = self.cell_centers()
        in_x = (xs >= area.x_min) & (xs <= area.x_max)
        in_y = (ys >= area.y_min) & (ys <= area.y_max)
        return in_y[:, None] & in_x[None, :]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GridSpec:
        return cls(float(d["x_min"]), float(d["y_min"]), float(d["resolution"]), int(d["nx"]), int(d["ny"]))


def grid_offsets(size: float = 5.0, resolution: float = 0.25) -> np.ndarray:
    """Offsets (R, 2) of a square of vertical rays, in the order of Isaac Lab's ``GridPatternCfg``."""
    steps = np.arange(-size / 2, size / 2 + 1e-9, resolution)
    gx, gy = np.meshgrid(steps, steps)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _finite_points(points: np.ndarray) -> np.ndarray:
    """The points (N, 3) without the rays that hit nothing."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts[np.all(np.isfinite(pts), axis=1)]


def elevation_map(points: np.ndarray, grid: GridSpec, reducer: str = "median") -> tuple[np.ndarray, np.ndarray]:
    """Reduce the hits (N, 3) of every cell to one height; returns ``(height float32, hit count)``."""
    if reducer not in REDUCERS:
        raise ValueError(f"reducer must be one of {REDUCERS}, got {reducer!r}")
    pts = _finite_points(points)
    ix, iy, inside = grid.cell_index(pts[:, 0], pts[:, 1])
    cell = (iy * grid.nx + ix)[inside]
    z = pts[inside, 2]
    count = np.bincount(cell, minlength=grid.nx * grid.ny)

    # sorted by cell, then height: every cell is one run of the array, from its lowest to its highest hit
    order = np.lexsort((z, cell))
    z_sorted = z[order]
    cells, first, n = np.unique(cell[order], return_index=True, return_counts=True)
    if reducer == "median":
        value = 0.5 * (z_sorted[first + (n - 1) // 2] + z_sorted[first + n // 2])
    elif reducer == "mean":
        value = np.bincount(cell, weights=z, minlength=len(count))[cells] / n
    elif reducer == "max":
        value = z_sorted[first + n - 1]
    else:
        value = z_sorted[first]
    height = np.full(len(count), np.nan, dtype=np.float32)
    height[cells] = value
    return height.reshape(grid.shape), count.reshape(grid.shape)


class ElevationMapper:
    """Collects ray hits step by step and makes the map at the end."""

    def __init__(self, grid: GridSpec):
        self.grid = grid
        self.num_points = 0
        self._chunks: list[np.ndarray] = []

    def add(self, points: np.ndarray) -> None:
        """Add hits (N, 3); those outside the grid are dropped."""
        pts = _finite_points(points)
        _, _, inside = self.grid.cell_index(pts[:, 0], pts[:, 1])
        self._chunks.append(pts[inside].astype(np.float32))
        self.num_points += len(self._chunks[-1])

    def points(self) -> np.ndarray:
        """All hits so far, (N, 3) float32."""
        return np.concatenate([np.zeros((0, 3), dtype=np.float32), *self._chunks])

    def finalize(self, reducer: str = "median") -> tuple[np.ndarray, np.ndarray]:
        """``(height, hit count)``, see :func:`elevation_map`."""
        return elevation_map(self.points(), self.grid, reducer)


def _index_in_group(sizes: np.ndarray) -> np.ndarray:
    """0, 1, .. size-1 for every group, one group after the other."""
    return np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)


class MeshHeightQuery:
    """Height of the top surface of a triangle mesh at any xy, as a ray straight down would see it.

    The triangles are sorted once into square buckets by their xy bounding boxes, so a query only tests the
    triangles of its own bucket. Vertical triangles are left out: seen from above they have no area.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64).reshape(-1, 3)]  # (T, 3, 3)
        x, y = tri[:, :, 0], tri[:, :, 1]
        # twice the signed area in the xy-plane
        area2 = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
        low, high = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
        size = (high - low).max(axis=1)
        keep = np.abs(area2) > 1e-12 * np.maximum(size, 1e-6) ** 2 + 1e-14
        low, high = low[keep], high[keep]
        self._tri, self._area2 = tri[keep], area2[keep]

        self._origin = low.min(axis=0)
        self._bucket_size = float(max(2.0 * np.median(size[keep]), 1e-3))
        self._shape = np.ceil((high.max(axis=0) - self._origin) / self._bucket_size).astype(np.int64) + 1
        # list every (triangle, bucket) pair and sort the pairs by bucket
        first = np.floor((low - self._origin) / self._bucket_size).astype(np.int64)
        last = np.floor((high - self._origin) / self._bucket_size).astype(np.int64)
        columns, rows = (last - first + 1).T
        tri_id = np.repeat(np.arange(len(low)), columns * rows)
        k = _index_in_group(columns * rows)
        bx = first[tri_id, 0] + k % columns[tri_id]
        by = first[tri_id, 1] + k // columns[tri_id]
        bucket = bx * self._shape[1] + by
        self._tri_ids = tri_id[np.argsort(bucket, kind="stable")]
        self._counts = np.bincount(bucket, minlength=self._shape.prod())
        self._starts = np.cumsum(self._counts) - self._counts

    def __call__(self, query_xy: np.ndarray) -> np.ndarray:
        """Heights (Q,) at the points (Q, 2+), NaN where there is no triangle."""
        xy = np.asarray(query_xy, dtype=np.float64)[:, :2]
        heights = [self._heights(xy[i : i + 65536]) for i in range(0, len(xy), 65536)]  # in pieces, for the memory
        return np.concatenate([np.zeros(0), *heights])

    def _heights(self, xy: np.ndarray) -> np.ndarray:
        bucket_xy = np.floor((xy - self._origin) / self._bucket_size).astype(np.int64)
        on_mesh = np.nonzero(np.all((bucket_xy >= 0) & (bucket_xy < self._shape), axis=1))[0]
        bucket = bucket_xy[on_mesh, 0] * self._shape[1] + bucket_xy[on_mesh, 1]
        # every (point, triangle) pair of the same bucket
        n = self._counts[bucket]
        point = np.repeat(on_mesh, n)
        triangle = self._tri_ids[np.repeat(self._starts[bucket], n) + _index_in_group(n)]

        # barycentric coordinates: the point is inside the triangle when none of the three is negative
        x, y, z = np.moveaxis(self._tri[triangle], 2, 0)
        px, py = xy[point, 0], xy[point, 1]
        area2 = self._area2[triangle]
        w0 = ((y[:, 1] - y[:, 2]) * (px - x[:, 2]) + (x[:, 2] - x[:, 1]) * (py - y[:, 2])) / area2
        w1 = ((y[:, 2] - y[:, 0]) * (px - x[:, 2]) + (x[:, 0] - x[:, 2]) * (py - y[:, 2])) / area2
        w2 = 1.0 - w0 - w1
        hit = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        height = w0 * z[:, 0] + w1 * z[:, 1] + w2 * z[:, 2]
        top = np.full(len(xy), -np.inf)
        np.maximum.at(top, point[hit], height[hit])
        return np.where(np.isfinite(top), top, np.nan)


def ground_truth_map(
    vertices: np.ndarray, faces: np.ndarray, grid: GridSpec, supersample: int = 3, query: MeshHeightQuery | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """True height of every cell: ``(mean, max - min)`` of ``supersample`` x ``supersample`` points in it, float32.

    A large max - min marks a cell with a step or a wall in it. An existing ``query`` of the same mesh saves time.
    """
    offsets = (np.arange(supersample) + 0.5) / supersample * grid.resolution
    xs = np.add.outer(grid.x_min + np.arange(grid.nx) * grid.resolution, offsets).ravel()
    ys = np.add.outer(grid.y_min + np.arange(grid.ny) * grid.resolution, offsets).ravel()
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    if query is None:
        query = MeshHeightQuery(vertices, faces)
    z = query(np.column_stack([xx.ravel(), yy.ravel()])).reshape(grid.ny, supersample, grid.nx, supersample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a cell outside the mesh is all NaN and stays NaN
        mean = np.nanmean(z, axis=(1, 3))
        spread = np.nanmax(z, axis=(1, 3)) - np.nanmin(z, axis=(1, 3))
    return mean.astype(np.float32), spread.astype(np.float32)


def truth_at_hits_map(
    points: np.ndarray, grid: GridSpec, query: MeshHeightQuery, reducer: str = "median"
) -> np.ndarray:
    """The map that a perfect sensor would have made from the same rays: true heights under the hits, reduced alike.

    The difference to it is the error of the sensor alone. The difference to :func:`ground_truth_map` also contains
    where in each cell the rays happened to land.
    """
    pts = _finite_points(points)
    return elevation_map(np.column_stack([pts[:, :2], query(pts)]), grid, reducer)[0]
