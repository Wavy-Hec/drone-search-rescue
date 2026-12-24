"""Survey patterns and polyline geometry in numpy. Points are (N, 3) in the world frame [m], z is the flight height."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

PATTERNS = ("lawnmower", "spiral", "figure8", "waypoints")


@dataclass(frozen=True)
class Area:
    """Axis-aligned rectangle in the world xy-plane [m]."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self):
        if not (self.x_max > self.x_min and self.y_max > self.y_min):
            raise ValueError(f"Degenerate area: {self}")

    @property
    def width(self) -> float:
        """Extent along x [m]."""
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        """Extent along y [m]."""
        return self.y_max - self.y_min

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    def inset(self, margin: float) -> Area:
        """The area without a ``margin`` on every side; a negative margin grows it."""
        return Area(self.x_min + margin, self.x_max - margin, self.y_min + margin, self.y_max - margin)

    def split(self, n: int, axis: str = "y") -> list[Area]:
        """``n`` equal strips, side by side along ``axis`` ("x" or "y")."""
        if axis == "y":
            edges = np.linspace(self.y_min, self.y_max, n + 1)
            return [Area(self.x_min, self.x_max, float(a), float(b)) for a, b in pairwise(edges)]
        edges = np.linspace(self.x_min, self.x_max, n + 1)
        return [Area(float(a), float(b), self.y_min, self.y_max) for a, b in pairwise(edges)]

    def contains(self, xy: np.ndarray, tol: float = 0.0) -> np.ndarray:
        """Boolean mask of the points (..., 2+) whose xy lies inside the area."""
        xy = np.asarray(xy)
        return (
            (xy[..., 0] >= self.x_min - tol)
            & (xy[..., 0] <= self.x_max + tol)
            & (xy[..., 1] >= self.y_min - tol)
            & (xy[..., 1] <= self.y_max + tol)
        )

    def as_tuple(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max), the order of the constructor."""
        return (self.x_min, self.x_max, self.y_min, self.y_max)


def _at_height(xy: np.ndarray, z: float) -> np.ndarray:
    return np.column_stack([xy, np.full(len(xy), float(z))])


def _without_repeats(points: np.ndarray) -> np.ndarray:
    """Drop every point that equals the one before it."""
    moved = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9
    return points[np.append(True, moved)]


def lawnmower(area: Area, spacing: float, altitude: float, *, direction: str = "x", turn: str = "round") -> np.ndarray:
    """Parallel lines across ``area``, at most ``spacing`` apart, flown back and forth.

    The area is cut into equal swaths with one line through the middle of each, so a sensor that sees ``spacing``
    wide covers all of it. The lines run along ``direction``. A "round" turn is a half circle outside the area,
    a "square" one follows the edge.
    """
    if spacing <= 0:
        raise ValueError("spacing must be > 0")
    if turn not in ("round", "square"):
        raise ValueError(f"turn must be 'round' or 'square', got {turn!r}")
    if direction not in ("x", "y"):
        raise ValueError(f"direction must be 'x' or 'y', got {direction!r}")
    # u runs along the lines, v across them
    if direction == "x":
        u_min, u_max, v_min, v_max = area.x_min, area.x_max, area.y_min, area.y_max
    else:
        u_min, u_max, v_min, v_max = area.y_min, area.y_max, area.x_min, area.x_max
    extent = v_max - v_min
    n_lines = max(1, math.ceil(extent / spacing - 1e-9))
    v_lines = v_min + extent / n_lines * (np.arange(n_lines) + 0.5)
    turn_angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 18)[1:-1]

    points: list[tuple[float, float]] = []
    for i, v in enumerate(v_lines):
        forward = i % 2 == 0
        start, end = (u_min, u_max) if forward else (u_max, u_min)
        points += [(start, v), (end, v)]
        if turn == "round" and i + 1 < n_lines:
            radius = 0.5 * (v_lines[i + 1] - v)
            v_mid = 0.5 * (v + v_lines[i + 1])
            outward = 1.0 if forward else -1.0
            points += [(end + outward * radius * math.cos(a), v_mid + radius * math.sin(a)) for a in turn_angles]
    uv = np.asarray(points, dtype=np.float64)
    return _at_height(uv if direction == "x" else uv[:, ::-1], altitude)


def _shrink(low: float, high: float, margin: float) -> tuple[float, float]:
    """The interval without ``margin`` at both ends, or its middle when nothing is left."""
    if high - margin < low + margin:
        return 0.5 * (low + high), 0.5 * (low + high)
    return low + margin, high - margin


def spiral(area: Area, spacing: float, altitude: float) -> np.ndarray:
    """Rectangular spiral from the outside in. The outer ring runs half a ``spacing`` inside the area."""
    if spacing <= 0:
        raise ValueError("spacing must be > 0")
    eps = 1e-6
    x0, x1 = _shrink(area.x_min, area.x_max, 0.5 * spacing)
    y0, y1 = _shrink(area.y_min, area.y_max, 0.5 * spacing)
    points = [(x0, y0)]
    while x1 - x0 > eps and y1 - y0 > eps:
        points += [(x1, y0), (x1, y1), (x0, y1)]
        next_x0, next_x1 = _shrink(x0, x1, spacing)
        next_y0, next_y1 = _shrink(y0, y1, spacing)
        points += [(x0, next_y0), (next_x0, next_y0)]
        x0, x1, y0, y1 = next_x0, next_x1, next_y0, next_y1
    # what is left in the middle is a line or a point
    if x1 - x0 > eps:
        points.append((x1, y0))
    elif y1 - y0 > eps:
        points.append((x0, y1))
    return _at_height(_without_repeats(np.asarray(points, dtype=np.float64)), altitude)


def figure8(area: Area, altitude: float, *, loops: int = 1) -> np.ndarray:
    """Closed figure eight (lemniscate of Gerono) that spans 90 % of ``area``."""
    cx, cy = area.center
    a = 0.5 * area.width * 0.9
    b = area.height * 0.9  # sin(t) cos(t) peaks at 1/2
    t = np.linspace(0.0, 2.0 * math.pi * loops, 240 * loops + 1)
    return _at_height(np.column_stack([cx + a * np.sin(t), cy + b * np.sin(t) * np.cos(t)]), altitude)


def resolve_pattern(pattern: str | None, waypoints_given: bool, default: str | None = "lawnmower") -> str | None:
    """Survey pattern from the options ``--pattern`` and ``--waypoints``; ``default`` when neither is given.

    A waypoint file next to a generated pattern is an error, because the pattern would ignore the file.
    """
    if waypoints_given and pattern not in (None, "waypoints"):
        raise ValueError(
            f"--waypoints needs --pattern waypoints (or no --pattern), not --pattern {pattern}: "
            "a generated pattern would ignore the file"
        )
    if pattern == "waypoints" and not waypoints_given:
        raise ValueError("--pattern waypoints needs --waypoints <file.csv|file.json>")
    return "waypoints" if waypoints_given else (pattern or default)


def read_waypoint_rows(path: str | Path) -> list[list[float]]:
    """Rows [x, y] or [x, y, z] of a ``.csv`` (a header is fine) or a ``.json`` file."""
    path = Path(path).expanduser()
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = rows.get("waypoints", rows.get("points"))
        return [[float(v) for v in row] for row in rows]
    rows = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                rows.append([float(v) for v in row if v.strip() != ""])
            except ValueError:
                continue  # header
    return rows


def waypoints_array(rows: Iterable[Sequence[float]], default_z: float) -> np.ndarray:
    """(N, 3) array of rows [x, y] or [x, y, z]; rows without z get ``default_z``."""
    out = []
    for row in rows:
        if len(row) not in (2, 3):
            raise ValueError(f"Waypoints need 2 or 3 values, got {row}")
        out.append([*row, default_z] if len(row) == 2 else row)
    if len(out) < 2:
        raise ValueError("At least two waypoints are needed.")
    return np.asarray(out, dtype=np.float64)


def load_waypoints(path: str | Path, default_z: float) -> np.ndarray:
    """:func:`read_waypoint_rows` as an (N, 3) array."""
    return waypoints_array(read_waypoint_rows(path), default_z)


def build_env_paths(
    pattern: str,
    num_envs: int,
    area: Area,
    spacing: float,
    altitude: float,
    *,
    waypoints: np.ndarray | None = None,
    multi_env_mode: str = "split",
    direction: str = "x",
    turn: str = "round",
    figure8_loops: int = 1,
) -> list[np.ndarray]:
    """One path per drone. Custom ``waypoints`` keep their own height.

    With ``multi_env_mode="split"`` the drones share the work: each gets its own strip of the area (lawnmower,
    spiral) or its own starting point on a closed path. With ``"copy"`` all fly the same path.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown pattern {pattern!r}; choose from {PATTERNS}")
    if multi_env_mode not in ("split", "copy"):
        raise ValueError(f"multi_env_mode must be 'split' or 'copy', got {multi_env_mode!r}")
    split = multi_env_mode == "split" and num_envs > 1
    if pattern in ("lawnmower", "spiral"):
        # strips across the line direction keep every line at full length
        strips = area.split(num_envs, axis="y" if direction == "x" else "x") if split else [area] * num_envs
        if pattern == "lawnmower":
            return [lawnmower(a, spacing, altitude, direction=direction, turn=turn) for a in strips]
        return [spiral(a, spacing, altitude) for a in strips]
    if pattern == "figure8":
        path = figure8(area, altitude, loops=figure8_loops)
    elif waypoints is None:
        raise ValueError("pattern='waypoints' needs a waypoint array")
    else:
        path = np.asarray(waypoints, dtype=np.float64)
    closed = np.linalg.norm(path[0] - path[-1]) < 1e-6
    if not (split and closed):
        return [path.copy() for _ in range(num_envs)]
    # starts are 1/(2n) of the loop apart: half a loop apart, two drones would meet where the eight crosses itself
    ring = path[:-1]
    starts = [int(round(i * len(ring) / (2 * num_envs))) for i in range(num_envs)]
    return [np.vstack([ring[k:], ring[: k + 1]]) for k in starts]


def cumulative_length(points: np.ndarray) -> np.ndarray:
    """Arclength at every vertex of a polyline, shape (N,), starting at 0."""
    steps = np.linalg.norm(np.diff(np.asarray(points, dtype=np.float64), axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def polyline_length(points: np.ndarray) -> float:
    """Length of a polyline [m]."""
    return float(cumulative_length(points)[-1])


def resample_polyline(points: np.ndarray, ds: float) -> tuple[np.ndarray, np.ndarray]:
    """Add points until neighbours are at most ``ds`` apart; returns ``(points (M, 3), arclength (M,))``.

    Every original vertex stays, so corners are not cut and the length does not change.
    """
    if ds <= 0:
        raise ValueError("ds must be > 0")
    points = _without_repeats(np.asarray(points, dtype=np.float64))
    if len(points) < 2:
        return points, np.zeros(len(points))
    seg = np.diff(points, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(seg, axis=1) / ds - 1e-9)).astype(np.int64)
    idx = np.repeat(np.arange(len(seg)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1  # 1..n within each segment
    out = np.vstack([points[:1], points[idx] + (k / n[idx])[:, None] * seg[idx]])
    return out, cumulative_length(out)


def point_at_arclength(points: np.ndarray, s_cum: np.ndarray, s: np.ndarray | float) -> np.ndarray:
    """Points of a polyline at arclength ``s``, clamped to its ends. ``s_cum`` is :func:`cumulative_length`."""
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, s_cum[-1])
    return np.stack([np.interp(s, s_cum, points[:, k]) for k in range(points.shape[1])], axis=-1)


def distance_to_polyline(
    query: np.ndarray, polyline: np.ndarray, *, planar: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Distance of every query point (Q, 3) to a polyline, and the index of the nearest segment.

    ``planar`` looks at x and y only.
    """
    q = np.asarray(query, dtype=np.float64)
    p = np.asarray(polyline, dtype=np.float64)
    dims = 2 if planar else min(q.shape[1], p.shape[1])
    q, p = q[:, :dims], p[:, :dims]
    if len(p) == 1:
        return np.linalg.norm(q - p[0], axis=1), np.zeros(len(q), dtype=np.int64)
    start = p[:-1]
    seg = p[1:] - start
    seg_sq = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-18)
    dist = np.empty(len(q))
    index = np.empty(len(q), dtype=np.int64)
    chunk = 4096  # every point meets every segment, so go in pieces to limit the memory
    for i in range(0, len(q), chunk):
        part = q[i : i + chunk]
        t = np.clip(np.einsum("qsd,sd->qs", part[:, None] - start[None], seg) / seg_sq, 0.0, 1.0)
        closest = start[None] + t[..., None] * seg[None]
        d_sq = np.sum((part[:, None] - closest) ** 2, axis=-1)
        nearest = np.argmin(d_sq, axis=1)
        index[i : i + chunk] = nearest
        dist[i : i + chunk] = np.sqrt(d_sq[np.arange(len(part)), nearest])
    return dist, index
