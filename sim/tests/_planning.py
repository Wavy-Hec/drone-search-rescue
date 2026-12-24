"""What the planning tests share: maps from a height function, and a slow reference for the A*."""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from drone_lab.mapping import GridSpec


def grid_of(width_m: float, height_m: float, resolution: float = 0.25) -> tuple[GridSpec, np.ndarray, np.ndarray]:
    """A grid with its corner at the origin, and the x and y of its cell centres ``(ny, nx)``."""
    grid = GridSpec(0.0, 0.0, resolution, round(width_m / resolution), round(height_m / resolution))
    return grid, *np.meshgrid(*grid.cell_centers())


def reference_costs(cost: np.ndarray, cells: list, resolution: float, direction_cost=None) -> np.ndarray:
    """Least cost ``(len(cells), ny, nx)`` from each of ``cells`` to every cell.

    Scipy's Dijkstra on the planner's graph, built move by move: 8 neighbours, a move costs its length times the mean
    cost of its two cells, and a diagonal may not cut a corner.
    """
    ny, nx = cost.shape
    free = np.isfinite(cost)
    index = np.arange(ny * nx).reshape(ny, nx)
    extra = np.zeros((4, ny, nx)) if direction_cost is None else direction_cost
    rows, cols, weights = [], [], []
    for axis, (dy, dx) in enumerate(((0, 1), (1, 0), (1, 1), (1, -1))):
        length = resolution * math.hypot(dx, dy)
        for y in range(ny - dy):
            for x in range(max(0, -dx), nx - max(0, dx)):
                y2, x2 = y + dy, x + dx
                if not (free[y, x] and free[y2, x2] and free[y, x2] and free[y2, x]):
                    continue
                weight = 0.5 * length * (cost[y, x] + cost[y2, x2] + extra[axis, y, x] + extra[axis, y2, x2])
                rows += [index[y, x], index[y2, x2]]
                cols += [index[y2, x2], index[y, x]]
                weights += [weight, weight]
    graph = coo_matrix((weights, (rows, cols)), shape=(ny * nx, ny * nx)).tocsr()
    return dijkstra(graph, indices=[index[tuple(c)] for c in cells]).reshape(len(cells), ny, nx)
