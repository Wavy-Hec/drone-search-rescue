"""Did a walk rescue the person? The strict success rule of the rescue finale.

A robot *arrives* when the path follower says it reached the end of the route. That alone does not make a rescue:
the robot may tip over right after arriving, the walk may end before it has stood there for the hold, and a route
planned on a drone's pin may end next to the pin rather than next to the real person. A walk is a *strict success*
only when all of these hold:

1. the robot arrived;
2. it did not fall between arriving and the end of the walk;
3. it stood there for the whole hold (the walk was not cut short by a fall out of retries, the time limit or a
   stop);
4. where it stopped is within ``radius_m`` of the centre of the nearest real person (the simulator's ground truth,
   not the pin it walked to).

Did it run into anything on the way? :func:`object_outlines` takes the site's objects from the ground truth (their
footprint outlines; a tree by its trunk, a circle of :data:`TREE_TRUNK_RADIUS_M`; not the landing pad, which the
robot walks on), :func:`closest_approach` finds the object the robot's centre came closest to, and :func:`contacts`
the objects it came within :data:`CONTACT_DISTANCE_M` of. Trees and people have no colliders in the simulator, so
a robot can walk through them there: only this check counts those.

How did it stop next to the person? :func:`approach_walk_metrics` measures the end of a walk against the person's
outline: how far the robot's centre stood off it at the end of the hold (:func:`outline_distance`) and how much
closer it came during the hold, how far its heading was off the bearing to the person's centre
(:func:`facing_error_deg`) and how far it drifted; and over the whole walk the closest its body came to the outline
(:func:`body_gap`, the body being the rectangle of :func:`body_rectangle`), its top speed and the fastest turn it was
commanded on steep ground.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .traversability import points_in_polygon

TREE_TRUNK_RADIUS_M = 0.2
"""A tree counts by its trunk, a circle of this radius at its origin [m] (the site's trunks are 0.05-0.2 m thick in
radius; the crowns are well above the robot)."""

CONTACT_DISTANCE_M = 0.25
"""A robot whose centre comes this close to an object's outline touches it [m]: about half the custom quadruped's
width (0.47 m, feet included)."""

BODY_LENGTH_M = 0.89
"""Length of the custom quadruped's footprint, feet included [m]."""

BODY_WIDTH_M = 0.47
"""Width of the custom quadruped's footprint, feet included [m]."""

STEEP_SLOPE_DEG = 17.0
"""Ground at least this steep counts as steep for :func:`approach_walk_metrics` [deg]: there a turn can make the
custom quadruped's policy run away downhill (the teaming README, "Steep ground along the fall line")."""

_TIME_TOLERANCE_S = 1e-6
"""A walk's row at the time of the arrival or of the end of the hold counts as at it, whatever the float rounding of
the times [s]."""

NOT_ARRIVED = "not_arrived"
FELL_AFTER_ARRIVAL = "fell_after_arrival"
HOLD_NOT_COMPLETED = "hold_not_completed"
NO_DISTANCE = "no_distance"
TOO_FAR = "too_far"
FAILURE_REASONS = (NOT_ARRIVED, FELL_AFTER_ARRIVAL, HOLD_NOT_COMPLETED, NO_DISTANCE, TOO_FAR)
"""Why a walk is not a strict success, in the order :func:`strict_success` checks them."""


def falls_after(arrival_t: float | None, fall_times: Sequence[float]) -> int:
    """Falls at or after the arrival time (a fall in the step of the arrival counts); 0 without an arrival."""
    if arrival_t is None or math.isnan(arrival_t):
        return 0
    return sum(t >= arrival_t for t in fall_times)


def strict_success(
    arrival_t: float | None,
    fall_times: Sequence[float],
    hold_completed: bool,
    distance_m: float | None,
    radius_m: float,
) -> tuple[bool, str]:
    """``(success, reason)`` of one walk; ``reason`` is ``""`` on success, else the first of :data:`FAILURE_REASONS`
    that applies.

    ``arrival_t``: sim time of the arrival [s] (None or NaN: never arrived). ``fall_times``: sim times of all falls
    [s]. ``hold_completed``: the robot stood at the goal for the whole hold. ``distance_m``: final distance from the
    robot to the centre of the nearest real person [m] (None or NaN: unknown, which fails the rule).
    """
    if arrival_t is None or math.isnan(arrival_t):
        return False, NOT_ARRIVED
    if falls_after(arrival_t, fall_times):
        return False, FELL_AFTER_ARRIVAL
    if not hold_completed:
        return False, HOLD_NOT_COMPLETED
    if distance_m is None or math.isnan(distance_m):
        return False, NO_DISTANCE
    if distance_m > radius_m:
        return False, TOO_FAR
    return True, ""


# ------------------------------------------------------------------------------------------------- objects
def object_outlines(objects: Iterable[Mapping]) -> list[tuple[str, np.ndarray]]:
    """``(name, outline (K, 2) [m])`` of every object a robot can run into, from ground-truth records (``name``,
    ``category``, ``footprint_xy``, ``position``): the footprint, or for a tree a circle of
    :data:`TREE_TRUNK_RADIUS_M` around its origin; the landing pad is left out."""
    out = []
    for o in objects:
        category = str(o.get("category") or "")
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
    """Distance of the points ``xy`` ``(N, 2)`` [m] to a closed outline ``(K, 2)`` [m], ``(N,)`` [m]; 0 inside it."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    a = np.asarray(outline, dtype=float).reshape(-1, 2)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    ap = xy[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nkd,kd->nk", ap, ab) / np.maximum(np.einsum("kd,kd->k", ab, ab), 1e-12), 0.0, 1.0)
    d = np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)
    return np.where(points_in_polygon(xy[:, 0], xy[:, 1], a), 0.0, d)


def closest_approach(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]]) -> tuple[str | None, float]:
    """The object a path ``(N, 2)`` [m] came closest to, and how close [m] (0: it went through it); ``(None, inf)``
    without objects or points."""
    xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    best: tuple[str | None, float] = (None, math.inf)
    if len(xy) == 0:
        return best
    for name, outline in outlines:
        d = float(outline_distance(xy, outline).min())
        if d < best[1]:
            best = (name, d)
    return best


def contacts(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]], distance_m: float) -> list[str]:
    """Names of the objects a path ``(N, 2)`` [m] came within ``distance_m`` of, in the order of ``outlines``."""
    xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return []
    return [name for name, outline in outlines if float(outline_distance(xy, outline).min()) < distance_m]


# ------------------------------------------------------------------------------------------------- the stop
def _body_corners(xy: np.ndarray, yaw: np.ndarray, length: float, width: float) -> np.ndarray:
    """Corners ``(N, 4, 2)`` [m] of the bodies at the poses ``xy`` ``(N, 2)`` [m], ``yaw`` ``(N,)`` [rad]:
    counter-clockwise from the front right."""
    body = 0.5 * np.array([[length, -width], [length, width], [-length, width], [-length, -width]])
    forward = np.column_stack([np.cos(yaw), np.sin(yaw)])
    left = np.column_stack([-np.sin(yaw), np.cos(yaw)])
    return xy[:, None, :] + body[None, :, :1] * forward[:, None, :] + body[None, :, 1:] * left[:, None, :]


def body_rectangle(xy: ArrayLike, yaw: float, length: float, width: float) -> np.ndarray:
    """The footprint of a robot at ``xy`` [m] heading ``yaw`` [rad]: the corners ``(4, 2)`` [m] of a ``length`` x
    ``width`` rectangle [m] centred on ``xy`` with its length along the heading, counter-clockwise from the front
    right."""
    return _body_corners(np.asarray(xy, dtype=float).reshape(1, 2), np.array([float(yaw)]), length, width)[0]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """z component of the cross product of 2-vectors (the last axis)."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _body_gaps(xy: np.ndarray, yaw: np.ndarray, outline: np.ndarray, length: float, width: float) -> np.ndarray:
    """:func:`body_gap` of the poses ``xy`` ``(N, 2)`` [m], ``yaw`` ``(N,)`` [rad] at once, ``(N,)`` [m].

    Two polygons that do not overlap are closest between a corner of one and an edge of the other, so the gap is the
    smaller of the outline's corners to the body (in the body's frame, where the body is a box around its centre)
    and the body's corners to the outline. Both are 0 when one polygon holds a corner of the other; the only overlap
    they miss is edges crossing with every corner outside, which the crossing test finds.
    """
    poly = np.asarray(outline, dtype=float).reshape(-1, 2)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    d = poly[None, :, :] - xy[:, None, :]
    local = np.stack([c * d[..., 0] + s * d[..., 1], c * d[..., 1] - s * d[..., 0]], axis=-1)
    outside = np.maximum(np.abs(local) - 0.5 * np.array([length, width]), 0.0)
    gap = np.hypot(outside[..., 0], outside[..., 1]).min(axis=1)
    a = _body_corners(xy, yaw, length, width)
    gap = np.minimum(gap, outline_distance(a.reshape(-1, 2), poly).reshape(-1, 4).min(axis=1))
    # a body edge a -> b and an outline edge p -> q cross when each has the other's ends on either side of it
    b = np.roll(a, -1, axis=1)[:, :, None, :]
    a = a[:, :, None, :]
    p, q = poly[None, None, :, :], np.roll(poly, -1, axis=0)[None, None, :, :]
    across_body_edge = _cross(b - a, p - a) * _cross(b - a, q - a) < 0.0
    across_outline_edge = _cross(q - p, a - p) * _cross(q - p, b - p) < 0.0
    return np.where((across_body_edge & across_outline_edge).any(axis=(1, 2)), 0.0, gap)


def body_gap(xy: ArrayLike, yaw: float, outline: ArrayLike, length: float, width: float) -> float:
    """Gap between the footprint of a robot at ``xy`` [m] heading ``yaw`` [rad] (:func:`body_rectangle` of
    ``length`` x ``width`` [m]) and a closed outline ``(K, 2)`` [m]: the shortest distance between the two [m], 0 when
    they touch or overlap."""
    xy = np.asarray(xy, dtype=float).reshape(1, 2)
    return float(_body_gaps(xy, np.array([float(yaw)]), outline, length, width)[0])


def facing_error_deg(xy: ArrayLike, yaw: float, target_xy: ArrayLike) -> float:
    """How far the heading ``yaw`` [rad] of a robot at ``xy`` [m] is off the bearing from there to ``target_xy`` [m],
    in [0, 180] [deg]; NaN when the robot stands on the target (there is no bearing)."""
    dx, dy = np.asarray(target_xy, dtype=float).reshape(2) - np.asarray(xy, dtype=float).reshape(2)
    if dx == 0.0 and dy == 0.0:
        return math.nan
    error = math.degrees(math.atan2(dy, dx) - float(yaw))
    return abs((error + 180.0) % 360.0 - 180.0)


def _rounded(value: float, digits: int) -> float:
    """``value`` rounded for a summary (never -0.0)."""
    return round(float(value), digits) + 0.0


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
    """How one robot's walk ended next to the person, for the walk's summary (plain JSON values, rounded).

    The rows of the walk, in time order: ``t`` (N,) sim time [s], ``xy`` (N, 2) the robot's centre [m], ``yaw`` (N,)
    its heading [rad], ``speed`` (N,) its horizontal speed [m/s], ``yaw_rate_cmd`` (N,) the commanded yaw rate
    [rad/s], ``slope_deg`` (N,) the slope of the ground under it [deg] (NaN: unknown, not steep). ``arrival_t``: sim
    time of the arrival [s] (None or NaN: it never arrived); ``hold_end_t``: the end of the hold [s] (None or NaN:
    the last row). ``outline`` (K, 2): the person's outline [m] (None: unknown); ``centre_xy``: their centre [m]. The
    body is a ``length`` x ``width`` rectangle [m] around the robot's centre (:func:`body_rectangle`).

    A value that is not finite (NaN, as a simulator step that blew up leaves it) is unknown, and each measure leaves
    out the rows where a value it needs is unknown: a row without a known time, position and heading counts for none
    of the measures of where the robot was, a row without a known speed (yaw-rate command) not for the top speed (the
    fastest turn). A measure without a row left is None, so none is ever NaN.

    At the arrival (the first row at or after ``arrival_t``) and at the end of the hold (the last row at or before
    ``hold_end_t``, not before the arrival's):

    * ``stand_off_m``: from the robot's centre to the outline at the end of the hold [m] (0 inside it);
    * ``closing_m``: the stand-off at the arrival minus that at the end of the hold [m] (negative: it backed away);
    * ``facing_error_deg``: the heading against the bearing to the person's centre at the end of the hold [deg]
      (:func:`facing_error_deg`);
    * ``hold_drift_m``: how far the robot's centre moved from the arrival to the end of the hold [m];

    and over every row:

    * ``body_gap_min_m``: the closest the body came to the outline [m] (:func:`body_gap`; 0: it touched it);
    * ``top_speed_mps``: the highest speed [m/s];
    * ``steep_yaw_rate_max``: the largest commanded yaw rate, in either direction, on ground of
      :data:`STEEP_SLOPE_DEG` or steeper [rad/s] (0 when the walk never got that steep).

    Without an arrival the first four are None, without an outline the three that need it, without rows all of them.
    """
    t = np.asarray(t, dtype=float).reshape(-1)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    yaw = np.asarray(yaw, dtype=float).reshape(-1)
    speed = np.asarray(speed, dtype=float).reshape(-1)
    turns = np.abs(np.asarray(yaw_rate_cmd, dtype=float).reshape(-1))
    steep = np.asarray(slope_deg, dtype=float).reshape(-1) >= STEEP_SLOPE_DEG
    out: dict = dict.fromkeys(
        (
            "stand_off_m",
            "closing_m",
            "body_gap_min_m",
            "facing_error_deg",
            "hold_drift_m",
            "top_speed_mps",
            "steep_yaw_rate_max",
        )
    )
    known_speed, known_turn = np.isfinite(speed), np.isfinite(turns)
    if known_speed.any():
        out["top_speed_mps"] = _rounded(speed[known_speed].max(), 3)
    if known_turn.any():
        out["steep_yaw_rate_max"] = _rounded(np.max(turns[known_turn & steep], initial=0.0), 3)
    posed = np.isfinite(t) & np.isfinite(xy).all(axis=1) & np.isfinite(yaw)
    t, xy, yaw = t[posed], xy[posed], yaw[posed]
    if len(t) == 0:
        return out
    poly = None if outline is None else np.asarray(outline, dtype=float).reshape(-1, 2)
    if poly is not None:
        # all of the body lies within half its diagonal of its centre, so only the rows whose centre comes within
        # that of the closest centre can hold the closest body
        centre_distance = outline_distance(xy, poly)
        near = centre_distance <= centre_distance.min() + 0.5 * math.hypot(length, width)
        out["body_gap_min_m"] = _rounded(_body_gaps(xy[near], yaw[near], poly, length, width).min(), 3)
    if arrival_t is None or math.isnan(arrival_t):
        return out
    arrival = int(np.searchsorted(t, arrival_t - _TIME_TOLERANCE_S))
    if arrival == len(t):
        return out
    end = len(t) - 1
    if hold_end_t is not None and not math.isnan(hold_end_t):
        end = max(arrival, int(np.searchsorted(t, hold_end_t + _TIME_TOLERANCE_S, side="right")) - 1)
    if poly is not None:
        at_arrival, at_end = outline_distance(xy[[arrival, end]], poly)
        out["stand_off_m"] = _rounded(at_end, 3)
        out["closing_m"] = _rounded(at_arrival - at_end, 3)
    facing = facing_error_deg(xy[end], yaw[end], centre_xy)
    out["facing_error_deg"] = None if math.isnan(facing) else _rounded(facing, 2)
    out["hold_drift_m"] = _rounded(np.linalg.norm(xy[end] - xy[arrival]), 3)
    return out
