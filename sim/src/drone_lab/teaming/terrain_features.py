"""Slope, step and roughness of an elevation grid, cell by cell.

After the filters in Wermelinger et al., "Navigation planning for legged robots in challenging terrain", IROS 2016.
Grids are ``(ny, nx)`` heights [m], NaN where unknown.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def window_cells(radius_m: float, resolution: float) -> int:
    """Half-size of a window in whole cells, at least one."""
    return max(1, int(round(radius_m / resolution)))


def mean_height(z: np.ndarray) -> float:
    """Mean of the known heights (0 without any)."""
    return float(np.nanmean(z)) if np.isfinite(z).any() else 0.0


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The value of smaller magnitude where both have the same sign, else 0."""
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def fill_small_holes(z: np.ndarray, iterations: int = 2, min_neighbors: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Give unknown cells with enough known neighbours (of 8) their mean height, ``iterations`` times over.

    Returns the filled copy and a mask of the filled cells. Large gaps stay unknown.
    """
    out = np.array(z, dtype=float)
    filled = np.zeros(out.shape, dtype=bool)
    neighbours = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    for _ in range(iterations):
        known = np.isfinite(out)
        total = ndimage.correlate(np.where(known, out, 0.0), neighbours, mode="constant")
        count = ndimage.correlate(known.astype(float), neighbours, mode="constant")
        fill = ~known & (count >= min_neighbors)
        if not fill.any():
            break
        out[fill] = total[fill] / count[fill]
        filled |= fill
    return out, filled


def plane_fit(
    z: np.ndarray, resolution: float, radius_m: float, min_valid_fraction: float, z_ref: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares plane through the known cells of a disk around every cell.

    Heights are centred on ``z_ref`` (default: their mean) for numerical accuracy only. Returns the gradient
    ``(2, ny, nx)`` as ``(dz/dx, dz/dy)``, the RMS residual [m], and where both are valid (NaN elsewhere): the cell
    itself and at least ``min_valid_fraction`` of its disk must be known.
    """
    r = window_cells(radius_m, resolution)
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (dx**2 + dy**2 <= (r + 0.5) ** 2).astype(float)
    x, y = dx * resolution, dy * resolution
    known = np.isfinite(z)
    heights = np.where(known, z - (mean_height(z) if z_ref is None else z_ref), 0.0)

    def window_sum(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return ndimage.correlate(values, weights, mode="constant")

    ones = known.astype(float)
    s1 = window_sum(ones, disk)
    sx, sy = window_sum(ones, disk * x), window_sum(ones, disk * y)
    sxx, sxy = window_sum(ones, disk * x * x), window_sum(ones, disk * x * y)
    syy = window_sum(ones, disk * y * y)
    sz, szz = window_sum(heights, disk), window_sum(heights * heights, disk)
    sxz, syz = window_sum(heights, disk * x), window_sum(heights, disk * y)

    valid = known & (s1 >= max(3.0, min_valid_fraction * disk.sum()))
    # normal equations of z = plane[0] + plane[1] x + plane[2] y, one 3 x 3 system per valid cell
    a = np.stack([s1, sx, sy, sx, sxx, sxy, sy, sxy, syy], axis=-1)[valid].reshape(-1, 3, 3)
    b = np.stack([sz, sxz, syz], axis=-1)[valid]
    # a tiny ridge keeps windows solvable whose known cells all lie on one line
    ridge = 1e-10 * np.maximum(np.einsum("nii->ni", a), 1e-12)
    plane = np.linalg.solve(a + ridge[:, :, None] * np.eye(3), b[..., None])[..., 0]
    squared_error = szz[valid] - 2.0 * np.einsum("ij,ij->i", plane, b) + np.einsum("ni,nij,nj->n", plane, a, plane)

    gradient = np.full((2, *z.shape), np.nan)
    gradient[:, valid] = plane[:, 1:].T
    roughness = np.full(z.shape, np.nan)
    roughness[valid] = np.sqrt(np.maximum(squared_error, 0.0) / s1[valid])
    return gradient, roughness, valid


def step_height(z: np.ndarray, resolution: float, radius_m: float) -> np.ndarray:
    """Largest height jump from each cell to those in a square window, with the local slope taken out [m].

    The slope is the minmod of the one-sided differences: a smooth incline has no step, and at a ledge the flat side
    wins, so the full height of the ledge is reported.
    """
    ny, nx = z.shape
    padded = np.pad(z, 1, constant_values=np.nan)
    along_x = np.nan_to_num(np.diff(padded[1:-1], axis=1))
    along_y = np.nan_to_num(np.diff(padded[:, 1:-1], axis=0))
    gx = minmod(along_x[:, 1:], along_x[:, :-1])  # height change per cell
    gy = minmod(along_y[1:], along_y[:-1])
    r = window_cells(radius_m, resolution)
    padded = np.pad(z, r, constant_values=np.nan)
    step = np.zeros((ny, nx))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            neighbour = padded[r + dy : r + dy + ny, r + dx : r + dx + nx]
            step = np.fmax(step, np.abs(neighbour - (z + gx * dx + gy * dy)))  # fmax skips unknown neighbours
    step[~np.isfinite(z)] = np.nan
    return step
