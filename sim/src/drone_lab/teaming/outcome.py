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
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .traversability import points_in_polygon

TREE_TRUNK_RADIUS_M = 0.2
"""A tree counts by its trunk, a circle of this radius at its origin [m] (the site's trunks are 0.05-0.2 m thick in
radius; the crowns are well above the robot)."""

CONTACT_DISTANCE_M = 0.25
"""A robot whose centre comes this close to an object's outline touches it [m]: about half the custom quadruped's
width (0.47 m, feet included)."""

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


def _distance_to_outline(xy: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Distance of the points ``(N, 2)`` to a closed outline [m]; 0 inside it."""
    a = outline
    b = np.roll(outline, -1, axis=0)
    ab = b - a
    ap = xy[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nkd,kd->nk", ap, ab) / np.maximum(np.einsum("kd,kd->k", ab, ab), 1e-12), 0.0, 1.0)
    d = np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)
    return np.where(points_in_polygon(xy[:, 0], xy[:, 1], outline), 0.0, d)


def closest_approach(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]]) -> tuple[str | None, float]:
    """The object a path ``(N, 2)`` [m] came closest to, and how close [m] (0: it went through it); ``(None, inf)``
    without objects or points."""
    xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    best: tuple[str | None, float] = (None, math.inf)
    if len(xy) == 0:
        return best
    for name, outline in outlines:
        d = float(_distance_to_outline(xy, outline).min())
        if d < best[1]:
            best = (name, d)
    return best


def contacts(path_xy: np.ndarray, outlines: Sequence[tuple[str, np.ndarray]], distance_m: float) -> list[str]:
    """Names of the objects a path ``(N, 2)`` [m] came within ``distance_m`` of, in the order of ``outlines``."""
    xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return []
    return [name for name, outline in outlines if float(_distance_to_outline(xy, outline).min()) < distance_m]
