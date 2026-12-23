"""Stand-in floors as buildings for the simulator: walls and rubble as boxes, several floors side by side.

A floor of :func:`~indoor_sar.standin.make_floor` is a grid of occupied cells. The simulator gets the same geometry, box
by box, so a robot in Isaac Sim and the 2-D stand-in see the same walls, and results can be compared.
"""

from __future__ import annotations

import numpy as np

from .standin import make_floor

__all__ = ["block_of_floors", "boxes", "floor_corners"]


def boxes(occupied: np.ndarray) -> np.ndarray:
    """Cover the occupied cells with rectangles, each cell once: ``(N, 4)`` ints ``(x0, y0, x1, y1)``, ends excluded.

    Greedy: from the first cell that is still uncovered as far right as possible, then as far up as the whole row
    fits. A wall becomes one box, a pile of rubble a handful.
    """
    left = np.asarray(occupied, dtype=bool).copy()
    ny, nx = left.shape
    out = []
    for y in range(ny):
        for x in np.flatnonzero(left[y]):
            if not left[y, x]:
                continue  # covered by a box that started further left in this row
            x1 = x + 1
            while x1 < nx and left[y, x1]:
                x1 += 1
            y1 = y + 1
            while y1 < ny and left[y1, x:x1].all():
                y1 += 1
            left[y:y1, x:x1] = False
            out.append((x, y, x1, y1))
    return np.array(out, dtype=int).reshape(-1, 4)


def floor_corners(floors: int, columns: int, size_m: tuple[float, float]) -> np.ndarray:
    """Lower-left corner of every floor, ``(N, 2)`` x, y [m], with ``columns`` floors side by side in a row."""
    i = np.arange(floors)
    return np.stack([i % columns, i // columns], axis=1) * np.array(size_m)


def block_of_floors(
    seeds: list[int], columns: int, size_m: tuple[float, float] = (12.0, 12.0), resolution: float = 0.1
) -> np.ndarray:
    """One grid with a floor of :func:`~indoor_sar.standin.make_floor` for every seed, ``columns`` of them in a row.
    Every floor has its own outer walls, so no way leads from one to the next."""
    corners = np.rint(floor_corners(len(seeds), columns, size_m) / resolution).astype(int)
    ny, nx = round(size_m[1] / resolution), round(size_m[0] / resolution)
    grid = np.ones((corners[-1, 1] + ny, columns * nx), dtype=bool)  # solid where there is no floor
    for seed, (x, y) in zip(seeds, corners, strict=True):
        grid[y : y + ny, x : x + nx] = make_floor(seed, size_m, resolution)[0]
    return grid
