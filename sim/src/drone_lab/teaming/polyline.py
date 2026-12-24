"""Routes as lines of points ``(N, 2)`` [m]: their length, their cost on the map, shortcuts and rounded corners."""

from __future__ import annotations

import math

import numpy as np

from drone_lab.paths import cumulative_length

from .traversability import TraversabilityMap

SPACING_M = 0.1  # between the points of a finished route
MAX_SHORTCUT_M = 8.0  # keeps the search for shortcuts short and the route near the planned one


def polyline_length(xy: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))


def resample_polyline(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points along the line, at most ``spacing`` apart, both ends included."""
    distinct = np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9
    xy = xy[np.concatenate([[True], distinct])]
    if len(xy) < 2:
        return xy
    s = cumulative_length(xy)
    at = np.linspace(0.0, s[-1], max(1, math.ceil(s[-1] / spacing)) + 1)
    return np.column_stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])


def steps(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Length ``(N - 1,)`` and unit direction ``(N - 1, 2)`` of each step (direction 0 where the points coincide)."""
    d = np.diff(xy, axis=0)
    length = np.linalg.norm(d, axis=1)
    moving = length > 1e-12
    direction = np.zeros_like(d)
    direction[moving] = d[moving] / length[moving, None]
    return length, direction


def _densify(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Points on the line at most ``spacing`` apart, every corner included."""
    pieces = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:], strict=True):
        n = max(1, math.ceil(np.linalg.norm(b - a) / spacing))
        pieces.append(a + (np.arange(1, n + 1) / n)[:, None] * (b - a))
    return np.concatenate(pieces)


def path_cost(tmap: TraversabilityMap, xy: np.ndarray) -> float:
    """Cost of walking along the line: length times the cost of the cells under it, cross slope included.

    ``inf`` if it touches a no-go cell, leaves the grid or climbs more steeply than the robot may.
    """
    points = _densify(xy, 0.25 * tmap.grid.resolution)
    cost = tmap.sample(tmap.cost, points, outside=np.inf)
    if not np.isfinite(cost).all():
        return math.inf
    length, direction = steps(points)
    start, end = points[:-1], points[1:]
    if tmap.no_climb_at(start, direction).any() or tmap.no_climb_at(end, direction).any():
        return math.inf
    share = np.zeros(len(points))  # the length each point stands for
    share[:-1] += 0.5 * length
    share[1:] += 0.5 * length
    cross_slope = tmap.cross_slope_cost_at(start, direction) + tmap.cross_slope_cost_at(end, direction)
    return float(np.sum(cost * share)) + float(np.sum(0.5 * length * cross_slope))


def shortcut_path(tmap: TraversabilityMap, xy: np.ndarray, *, tolerance: float = 0.02) -> np.ndarray:
    """Replace stretches of the line by straight segments, from each point the longest one that is allowed.

    A segment may cost a little more than the stretch it replaces (``tolerance`` 0.02: 2 %).
    """
    cost = np.cumsum([0.0] + [path_cost(tmap, xy[i : i + 2]) for i in range(len(xy) - 1)])
    s = cumulative_length(xy)

    def allowed(i: int, j: int) -> bool:
        shortcut = path_cost(tmap, xy[[i, j]])
        return math.isfinite(shortcut) and shortcut <= (1.0 + tolerance) * (cost[j] - cost[i]) + 1e-9

    kept = [0]
    while kept[-1] < len(xy) - 1:
        i = kept[-1]
        j = int(np.searchsorted(s, s[i] + MAX_SHORTCUT_M, side="right")) - 1  # the last point within that length
        while j > i + 1 and not allowed(i, j):
            j -= 1
        kept.append(max(j, i + 1))
    return xy[kept]


def _round_corners(xy: np.ndarray) -> np.ndarray:
    """Chaikin's corner cutting, three rounds. The ends stay."""
    for _ in range(3):
        cut = np.empty((2 * (len(xy) - 1), 2))
        cut[0::2] = 0.75 * xy[:-1] + 0.25 * xy[1:]
        cut[1::2] = 0.25 * xy[:-1] + 0.75 * xy[1:]
        xy = np.vstack([xy[:1], cut[1:-1], xy[-1:]])
    return xy


def smooth_path(tmap: TraversabilityMap, xy: np.ndarray, spacing: float = SPACING_M) -> tuple[np.ndarray, np.ndarray]:
    """Shorten the line and round its corners where that stays on free ground.

    Returns the line after the shortcuts, and the final one with points every ``spacing`` metres.
    """

    def walkable(line: np.ndarray) -> bool:
        return math.isfinite(path_cost(tmap, line))

    short = shortcut_path(tmap, xy)
    if len(short) < 3:
        return short, resample_polyline(short, spacing)
    smooth = _round_corners(short)
    if not walkable(smooth):  # then each corner on its own, between the middles of its two sides
        pieces = [short[:1]]
        for before, corner, after in zip(short[:-2], short[1:-1], short[2:], strict=True):
            sharp = np.vstack([0.5 * (before + corner), corner, 0.5 * (corner + after)])
            rounded = _round_corners(sharp)
            pieces.append(rounded if walkable(rounded) else sharp)
        smooth = np.vstack([*pieces, short[-1:]])
        if not walkable(smooth):
            smooth = short
    return short, resample_polyline(smooth, spacing)
