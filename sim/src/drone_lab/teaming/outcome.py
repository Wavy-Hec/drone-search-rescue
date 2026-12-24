"""How a walk to a person ended: the strict success rule, contacts with objects, and how the robot stopped."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .traversability import points_in_polygon

TREE_TRUNK_RADIUS_M = 0.2  # the site's trunks are 0.05-0.2 m; the crowns are well above the robot
CONTACT_DISTANCE_M = 0.25  # from the robot's centre to an outline: about half the custom quadruped's width
BODY_LENGTH_M = 0.89  # of the custom quadruped, feet included
BODY_WIDTH_M = 0.47
STEEP_SLOPE_DEG = 17.0  # from here on a turn can make the custom quadruped run away downhill
TIME_TOLERANCE_S = 1e-6  # for float rounding when a time is looked up in the rows of a walk

# why a walk is not a strict success
NOT_ARRIVED = "not_arrived"
FELL_AFTER_ARRIVAL = "fell_after_arrival"
HOLD_NOT_COMPLETED = "hold_not_completed"
NO_DISTANCE = "no_distance"
TOO_FAR = "too_far"


def _missing(value: float | None) -> bool:
    return value is None or math.isnan(value)


def falls_after(arrival_t: float | None, fall_times: Sequence[float]) -> int:
    """Number of falls at or after the arrival; 0 without an arrival (None or NaN)."""
    if _missing(arrival_t):
        return 0
    return sum(t >= arrival_t for t in fall_times)


def strict_success(
    arrival_t: float | None,
    fall_times: Sequence[float],
    hold_completed: bool,
    distance_m: float | None,
    radius_m: float,
) -> tuple[bool, str]:
    """``(success, reason)`` of one walk: the first rule it breaks, or "".

    The robot has to arrive, not fall afterwards, stand there for the whole hold, and have stopped within
    ``radius_m`` of the nearest real person's centre (``distance_m``). That is the simulator's ground truth, not the
    pin it walked to. Arriving alone would also count a robot that tips over at the goal or stops at a wrong pin.
    """
    if _missing(arrival_t):
        return False, NOT_ARRIVED
    if falls_after(arrival_t, fall_times):
        return False, FELL_AFTER_ARRIVAL
    if not hold_completed:
        return False, HOLD_NOT_COMPLETED
    if _missing(distance_m):
        return False, NO_DISTANCE
    if distance_m > radius_m:
        return False, TOO_FAR
    return True, ""


def object_outlines(objects: Iterable[Mapping]) -> list[tuple[str, np.ndarray]]:
    """``(name, outline (K, 2) [m])`` of the ground-truth objects a robot can run into. A tree counts by its trunk,
    and the landing pad is left out.

    Trees and people have no colliders in the simulator, so only this check notices a robot walking through one.
    """
    out = []
    for o in objects:
        category = o.get("category")
        if category == "landing_pad":
            continue
        if category == "tree":
            x, y = (float(v) for v in o["position"][:2])
            a = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
            outline = np.column_stack([x + TREE_TRUNK_RADIUS_M * np.cos(a), y + TREE_TRUNK_RADIUS_M * np.sin(a)])
        else:
            outline = np.asarray(o["footprint_xy"], dtype=float).reshape(-1, 2)
        out.append((str(o["name"]), outline))
    return out


def outline_distance(xy: ArrayLike, outline: ArrayLike) -> np.ndarray:
    """Distance ``(N,)`` of the points ``xy`` ``(N, 2)`` to a closed outline ``(K, 2)`` [m]; 0 inside it."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    a = np.asarray(outline, dtype=float).reshape(-1, 2)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    ap = xy[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nkd,kd->nk", ap, ab) / np.maximum(np.einsum("kd,kd->k", ab, ab), 1e-12), 0.0, 1.0)
    d = np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)
    return np.where(points_in_polygon(xy[:, 0], xy[:, 1], a), 0.0, d)


def closest_approach(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]]) -> tuple[str | None, float]:
    """The object a path ``(N, 2)`` came closest to and how close [m]; ``(None, inf)`` without objects or points."""
    best: tuple[str | None, float] = (None, math.inf)
    if len(path_xy) == 0:
        return best
    for name, outline in outlines:
        d = float(outline_distance(path_xy, outline).min())
        if d < best[1]:
            best = (name, d)
    return best


def contacts(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]], distance_m: float) -> list[str]:
    """Names of the objects a path ``(N, 2)`` came within ``distance_m`` of."""
    if len(path_xy) == 0:
        return []
    return [name for name, outline in outlines if outline_distance(path_xy, outline).min() < distance_m]


def body_corners(xy: np.ndarray, yaw: np.ndarray, length: float, width: float) -> np.ndarray:
    """Corners ``(N, 4, 2)`` [m] of a robot's body at the poses ``xy`` ``(N, 2)``, ``yaw`` ``(N,)``, counter-clockwise
    from the front right."""
    body = 0.5 * np.array([[length, -width], [length, width], [-length, width], [-length, -width]])
    forward = np.column_stack([np.cos(yaw), np.sin(yaw)])
    left = np.column_stack([-np.sin(yaw), np.cos(yaw)])
    return xy[:, None, :] + body[None, :, :1] * forward[:, None, :] + body[None, :, 1:] * left[:, None, :]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def body_gaps(xy: np.ndarray, yaw: np.ndarray, outline: np.ndarray, length: float, width: float) -> np.ndarray:
    """Shortest distance ``(N,)`` between the body at each pose (:func:`body_corners`) and an outline ``(K, 2)`` [m];
    0 when they touch or overlap."""
    # two polygons that do not overlap are closest at a corner of one of them: first the outline's corners to the body
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    d = outline[None, :, :] - xy[:, None, :]
    local = np.stack([c * d[..., 0] + s * d[..., 1], c * d[..., 1] - s * d[..., 0]], axis=-1)
    outside = np.maximum(np.abs(local) - 0.5 * np.array([length, width]), 0.0)
    gap = np.hypot(outside[..., 0], outside[..., 1]).min(axis=1)
    # then the body's corners to the outline
    a = body_corners(xy, yaw, length, width)
    gap = np.minimum(gap, outline_distance(a, outline).reshape(-1, 4).min(axis=1))
    # left is an overlap with every corner outside the other polygon: a body edge a-b crosses an outline edge p-q
    b = np.roll(a, -1, axis=1)[:, :, None, :]
    a = a[:, :, None, :]
    p, q = outline[None, None, :, :], np.roll(outline, -1, axis=0)[None, None, :, :]
    across_body_edge = _cross(b - a, p - a) * _cross(b - a, q - a) < 0.0
    across_outline_edge = _cross(q - p, a - p) * _cross(q - p, b - p) < 0.0
    return np.where((across_body_edge & across_outline_edge).any(axis=(1, 2)), 0.0, gap)


def facing_error_deg(xy: ArrayLike, yaw: float, target_xy: ArrayLike) -> float:
    """Angle in [0, 180] deg between the heading ``yaw`` [rad] at ``xy`` and the bearing to ``target_xy``; NaN when
    the robot stands on the target."""
    dx, dy = np.asarray(target_xy, dtype=float) - np.asarray(xy, dtype=float)
    if dx == 0.0 and dy == 0.0:
        return math.nan
    error = math.degrees(math.atan2(dy, dx) - float(yaw))
    return abs((error + 180.0) % 360.0 - 180.0)


def _rounded(value: float, digits: int = 3) -> float:
    return round(float(value), digits) + 0.0  # + 0.0 turns -0.0 into 0.0


def approach_walk_metrics(
    t: ArrayLike,
    xy: ArrayLike,
    yaw: ArrayLike,
    speed: ArrayLike,
    yaw_rate_cmd: ArrayLike,
    slope_deg: ArrayLike,
    arrival_t: float | None,
    hold_end_t: float | None,
    outline: ArrayLike | None,
    centre_xy: ArrayLike,
    length: float = BODY_LENGTH_M,
    width: float = BODY_WIDTH_M,
) -> dict:
    """How a walk ended next to the person, for its summary.

    The first six arguments are the rows of the walk in time order [s, m, rad, m/s, rad/s, deg]. A non-finite value
    is unknown, and a measure leaves out the rows where it needs one. ``arrival_t`` and ``hold_end_t`` [s] may be
    missing (None or NaN); the hold then ends with the last row. ``outline`` ``(K, 2)`` and ``centre_xy`` are the
    person's [m], and the body is a ``length`` x ``width`` rectangle [m].

    At the end of the hold, None without an arrival:

    * ``stand_off_m``: the robot's centre to the outline, 0 inside it
    * ``closing_m``: how much closer that is than at the arrival
    * ``facing_error_deg``: the heading against the bearing to the person's centre
    * ``hold_drift_m``: how far the robot moved since the arrival

    Over the whole walk:

    * ``body_gap_min_m``: the closest the body came to the outline
    * ``top_speed_mps``
    * ``steep_yaw_rate_max``: the fastest commanded turn on ground of :data:`STEEP_SLOPE_DEG` or more
    """
    out: dict[str, float | None] = {
        "stand_off_m": None,
        "closing_m": None,
        "body_gap_min_m": None,
        "facing_error_deg": None,
        "hold_drift_m": None,
        "top_speed_mps": None,
        "steep_yaw_rate_max": None,
    }
    t, yaw, speed, slope_deg = (np.asarray(v, dtype=float) for v in (t, yaw, speed, slope_deg))
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    turn = np.abs(np.asarray(yaw_rate_cmd, dtype=float))
    known_speed, known_turn = np.isfinite(speed), np.isfinite(turn)
    if known_speed.any():
        out["top_speed_mps"] = _rounded(speed[known_speed].max())
    if known_turn.any():
        out["steep_yaw_rate_max"] = _rounded(np.max(turn[known_turn & (slope_deg >= STEEP_SLOPE_DEG)], initial=0.0))

    known_pose = np.isfinite(t) & np.isfinite(xy).all(axis=1) & np.isfinite(yaw)
    t, xy, yaw = t[known_pose], xy[known_pose], yaw[known_pose]
    if len(t) == 0:
        return out
    if outline is not None:
        outline = np.asarray(outline, dtype=float).reshape(-1, 2)
        out["body_gap_min_m"] = _rounded(_closest_body_gap(xy, yaw, outline, length, width))
    hold = _hold_rows(t, arrival_t, hold_end_t)
    if hold is None:
        return out
    arrival, end = hold
    if outline is not None:
        at_arrival, at_end = outline_distance(xy[[arrival, end]], outline)
        out["stand_off_m"] = _rounded(at_end)
        out["closing_m"] = _rounded(at_arrival - at_end)
    facing = facing_error_deg(xy[end], yaw[end], centre_xy)
    out["facing_error_deg"] = None if math.isnan(facing) else _rounded(facing, 2)
    out["hold_drift_m"] = _rounded(np.linalg.norm(xy[end] - xy[arrival]))
    return out


def _closest_body_gap(xy: np.ndarray, yaw: np.ndarray, outline: np.ndarray, length: float, width: float) -> float:
    # The body lies within half its diagonal of its centre, so the poses whose centre is farther out than the closest
    # one by more than that cannot hold the closest body.
    centre_distance = outline_distance(xy, outline)
    near = centre_distance <= centre_distance.min() + 0.5 * math.hypot(length, width)
    return body_gaps(xy[near], yaw[near], outline, length, width).min()


def _hold_rows(t: np.ndarray, arrival_t: float | None, hold_end_t: float | None) -> tuple[int, int] | None:
    """The first row at or after the arrival and the last one of the hold; None when the robot never arrived."""
    if _missing(arrival_t):
        return None
    arrival = int(np.searchsorted(t, arrival_t - TIME_TOLERANCE_S))
    if arrival == len(t):
        return None
    if _missing(hold_end_t):
        return arrival, len(t) - 1
    end = int(np.searchsorted(t, hold_end_t + TIME_TOLERANCE_S, side="right")) - 1
    return arrival, max(arrival, end)
