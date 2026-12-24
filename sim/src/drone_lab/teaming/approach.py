"""The last metres to a person: a stop beside them, on the better side, at the end of a straight leg that faces them.

On steep ground the robot drifts downhill while it turns, or while it slows down across the slope. So the leg starts
where the robot can turn onto it, and it is long enough for the turn to be over before the robot slows down.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from itertools import count

import numpy as np
from numpy.typing import ArrayLike

from drone_lab.paths import cumulative_length

from .localization import wrap_angle
from .planner import PlanResult, astar, cost_to_come, direction_costs, json_xy, no_climb_masks, plan_path
from .polyline import SPACING_M, path_cost, polyline_length, resample_polyline, smooth_path
from .traversability import Footprint, TraversabilityMap, cell_window, points_in_polygon

# flaws of a leg that is taken for want of a better one
STEEP_START = "steep_start"  # it starts on ground too steep to turn on
SHORT_LEG = "short_leg"  # the full leg is blocked, so the robot still turns while it slows down


@dataclass(frozen=True)
class ApproachCfg:
    """Which stops and legs are tried, what rules them out and what makes one better than another."""

    stand_off_m: float = 1.0  # from the robot's centre to the person's footprint; its nose is then 0.55 m away
    bearing_step_deg: float = 10.0  # between the stops tried around the person
    ring_step_m: float = 0.25  # how much farther out to try if no stop of a ring works
    goal_snap_margin_m: float = 0.25
    """How far inside ``max_goal_snap_m``, the success radius, a stop must lie. The pin is not exactly where the person
    is: from a stop planned at 2.45 m, all 32 robots ended up 2.52-2.55 m away. Above 0.3 m there would be no stop left
    around the pin of a lying person."""
    leg_m: float = 2.0  # goal_slowdown_m + lookahead_m: the turn is over before the robot slows down
    leg_max_m: float = 4.0  # a leg that starts on steep ground grows up to this length
    leg_min_m: float = 0.8  # a blocked leg shrinks down to this length
    leg_step_m: float = 0.4
    lookahead_m: float = 0.8  # of the path follower: the robot turns onto the leg within about this distance
    goal_slowdown_m: float = 1.2  # of the path follower: where it starts to slow down for the stop
    turn_slope_deg: float = 17.0  # turning on steeper ground makes the walking policy run away downhill
    max_stop_slope_deg: float = 17.0
    max_descent_deg: float = 10.0  # towards the person: on 18 deg the robots crept up to 0.5 m closer while they held
    max_cross_slope_deg: float = 15.0  # over the slow end of the leg, where the robot drifts downhill
    max_junction_deg: float = 90.0  # turn onto the leg: no stops behind the person, where the robot would turn back
    max_steep_turn_deg: float = 20.0  # the same if the leg starts on steep ground
    w_side: float = 5.0  # metres of flat walking the best side is worth over the worst
    w_flaw: float = 20.0  # metres of flat walking a leg without a flaw is worth

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Approach:
    """The end of a route planned by :func:`plan_approach`."""

    stop_xy: np.ndarray
    yaw: float  # heading at the stop [rad], along the leg and towards the person's centre
    leg_start_xy: np.ndarray
    leg_m: float
    bearing_deg: float  # of the stop, seen from the person [0, 360)
    stand_off_m: float  # from the stop to the person's footprint
    side_cost: float  # 0 (best side) to 1
    flaws: list[str] = field(default_factory=list)  # STEEP_START or SHORT_LEG

    def to_dict(self) -> dict:
        return {
            "stop_xy": json_xy(self.stop_xy),
            "yaw": round(self.yaw, 4),
            "leg_start_xy": json_xy(self.leg_start_xy),
            "leg_m": round(self.leg_m, 3),
            "bearing_deg": round(self.bearing_deg, 2),
            "stand_off_m": round(self.stand_off_m, 3),
            "side_cost": round(self.side_cost, 4),
            "flaws": self.flaws,
        }


def footprint_distance(goal: Footprint, xy: ArrayLike) -> np.ndarray:
    """Distance of points ``(N, 2)`` to a footprint [m], 0 inside."""
    points = np.asarray(xy, dtype=float)
    if goal.polygon is None:
        return np.maximum(np.linalg.norm(points - [goal.x, goal.y], axis=1) - goal.radius, 0.0)
    corners = np.asarray(goal.polygon, dtype=float)
    edges = np.roll(corners, -1, axis=0) - corners
    from_corner = points[:, None, :] - corners[None]
    squared_length = np.maximum(np.einsum("kj,kj->k", edges, edges), 1e-18)  # a corner may be there twice
    along = np.einsum("nkj,kj->nk", from_corner, edges) / squared_length
    nearest = corners[None] + np.clip(along, 0.0, 1.0)[..., None] * edges[None]
    distance = np.min(np.linalg.norm(points[:, None, :] - nearest, axis=2), axis=1)
    return np.where(points_in_polygon(points[:, 0], points[:, 1], corners), 0.0, distance)


def stand_off_point(goal: Footprint, bearing_rad: float, distance_m: float) -> np.ndarray:
    """The point ``distance_m`` from a footprint in the direction ``bearing_rad`` from its centre [m]."""
    centre = np.array([goal.x, goal.y])
    outwards = np.array([math.cos(bearing_rad), math.sin(bearing_rad)])
    if goal.polygon is None:
        return centre + (goal.radius + distance_m) * outwards
    # the centre is inside, so the distance only grows on the way out: bisection
    farthest_corner = float(np.max(np.linalg.norm(np.asarray(goal.polygon) - centre, axis=1)))
    low, high = 0.0, farthest_corner + distance_m + 1.0
    for _ in range(48):
        middle = 0.5 * (low + high)
        if footprint_distance(goal, (centre + middle * outwards)[None])[0] < distance_m:
            low = middle
        else:
            high = middle
    return centre + high * outwards


def side_cost(bearing_rad: float, goal: Footprint, face_xy: ArrayLike | None = None) -> float:
    """How bad a side is to come from, 0 (best) to 1.

    Best is in front of a person whose face looks along the ground (``face_xy``), so that they see the robot come, and
    beside the body of one who lies on the back. A plain circle (a drone pin) has no better side.
    """
    if face_xy is not None:
        return 0.5 * (1.0 - math.cos(bearing_rad - math.atan2(face_xy[1], face_xy[0])))
    if goal.polygon is None:
        return 0.0
    corners = np.asarray(goal.polygon, dtype=float)
    edges = np.roll(corners, -1, axis=0) - corners
    body = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return math.cos(bearing_rad - math.atan2(body[1], body[0])) ** 2


def _max_slope_near(tmap: TraversabilityMap, xy: np.ndarray, radius_m: float) -> float:
    """Steepest known ground within ``radius_m`` [deg]."""
    window = cell_window(tmap.grid, xy - radius_m, xy + radius_m)
    xs, ys = tmap.grid.cell_centers()
    dx, dy = xs[window[1]] - xy[0], ys[window[0]] - xy[1]
    near = dx**2 + dy[:, None] ** 2 <= radius_m**2
    slopes = np.append(tmap.slope_deg[window][near], tmap.sample(tmap.slope_deg, xy[None]))
    return float(np.nanmax(slopes, initial=0.0))


def _cross_slope_deg(tmap: TraversabilityMap, a: np.ndarray, b: np.ndarray) -> float:
    """Steepest slope across the way from ``a`` to ``b`` [deg]."""
    length = float(np.linalg.norm(b - a))
    ux, uy = (b - a) / length
    n = max(2, math.ceil(length / (0.25 * tmap.grid.resolution)) + 1)
    gx, gy = tmap.gradient_at(a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)).T
    return float(np.degrees(np.arctan(np.max(np.abs(gy * ux - gx * uy)))))


def _turn_onto(route: np.ndarray, direction: np.ndarray, over_m: float) -> float:
    """Turn from the last ``over_m`` of a route into ``direction`` [deg], 0 if the route has no length."""
    length = polyline_length(route)
    if length < 1e-6:
        return 0.0
    s, before = cumulative_length(route), max(0.0, length - over_m)
    d = route[-1] - [np.interp(before, s, route[:, 0]), np.interp(before, s, route[:, 1])]
    if np.linalg.norm(d) < 1e-6:
        return 0.0
    return abs(math.degrees(wrap_angle(math.atan2(d[1], d[0]) - math.atan2(direction[1], direction[0]))))


@dataclass
class _Leg:
    """A free straight way to a stop."""

    start: np.ndarray
    start_cell: tuple[int, int]
    length_m: float
    cost: float
    steep_start: bool


def _free_leg(
    tmap: TraversabilityMap,
    reach_cost: np.ndarray,
    stop: np.ndarray,
    direction: np.ndarray,
    length_m: float,
    cfg: ApproachCfg,
) -> _Leg | None:
    """The leg of this length, None if the robot cannot get to its start or walk along it."""
    start = stop - length_m * direction
    iy, ix, inside = tmap.world_to_cell(*start)
    if not inside or math.isinf(reach_cost[iy, ix]):
        return None
    cost = path_cost(tmap, np.vstack([start, stop]))
    if math.isinf(cost):
        return None
    steep = _max_slope_near(tmap, start, cfg.lookahead_m) >= cfg.turn_slope_deg
    return _Leg(start, (int(iy), int(ix)), length_m, cost, steep)


def _choose_leg(
    tmap: TraversabilityMap, reach_cost: np.ndarray, stop: np.ndarray, direction: np.ndarray, cfg: ApproachCfg
) -> tuple[_Leg | None, list[str]]:
    """The leg to a stop, and its flaws: the shortest of at least ``leg_m`` with a gentle start, else the longest with a
    steep one, else a shorter one with a gentle start."""
    n_longer = math.floor((cfg.leg_max_m - cfg.leg_m) / cfg.leg_step_m + 1e-9)
    n_shorter = math.floor((cfg.leg_m - cfg.leg_min_m) / cfg.leg_step_m + 1e-9)
    longest = None
    for k in range(n_longer + 1):
        leg = _free_leg(tmap, reach_cost, stop, direction, round(cfg.leg_m + k * cfg.leg_step_m, 9), cfg)
        if leg is None:
            break
        if not leg.steep_start:
            return leg, []
        longest = leg
    if longest is not None:
        return longest, [STEEP_START]
    for k in range(1, n_shorter + 1):
        leg = _free_leg(tmap, reach_cost, stop, direction, round(cfg.leg_m - k * cfg.leg_step_m, 9), cfg)
        if leg is not None and not leg.steep_start:
            return leg, [SHORT_LEG]
    return None, []


@dataclass
class _Candidate:
    """A stop with its leg, both within the rules."""

    approach: Approach
    direction: np.ndarray  # unit vector along the leg
    leg: _Leg
    cost: float  # of getting there, with the terms for the side and the flaws


def _candidate(
    tmap: TraversabilityMap,
    reach_cost: np.ndarray,
    goal: Footprint,
    face_xy: ArrayLike | None,
    bearing: float,
    stop: np.ndarray,
    cfg: ApproachCfg,
) -> _Candidate | None:
    """The stop at ``bearing`` from the person, None if the ground there or on every leg to it breaks a rule.

    ``reach_cost`` holds the cost from the start to every cell (:func:`cost_to_come`).
    """
    to_centre = np.array([goal.x, goal.y]) - stop
    direction = to_centre / np.linalg.norm(to_centre)
    slope = np.nan_to_num(tmap.sample(tmap.slope_deg, stop[None])[0], nan=90.0)  # off the map or unknown: too steep
    descent = -float(tmap.gradient_at(stop[None])[0] @ direction)
    if slope > cfg.max_stop_slope_deg or math.degrees(math.atan(descent)) > cfg.max_descent_deg:
        return None
    leg, flaws = _choose_leg(tmap, reach_cost, stop, direction, cfg)
    if leg is None:
        return None
    slow_end = min(cfg.goal_slowdown_m, leg.length_m)
    if _cross_slope_deg(tmap, stop - slow_end * direction, stop) > cfg.max_cross_slope_deg:
        return None
    approach = Approach(
        stop_xy=stop,
        yaw=math.atan2(direction[1], direction[0]),
        leg_start_xy=leg.start,
        leg_m=leg.length_m,
        bearing_deg=math.degrees(bearing) % 360.0,
        stand_off_m=float(footprint_distance(goal, stop[None])[0]),
        side_cost=side_cost(bearing, goal, face_xy),
        flaws=flaws,
    )
    cost = float(reach_cost[leg.start_cell]) + leg.cost + cfg.w_side * approach.side_cost + cfg.w_flaw * len(flaws)
    return _Candidate(approach, direction, leg, cost)


def _plan_route(
    tmap: TraversabilityMap,
    plan: PlanResult,
    candidate: _Candidate,
    cfg: ApproachCfg,
    direction_cost: np.ndarray | None,
    no_climb: np.ndarray | None,
) -> PlanResult | None:
    """``plan`` with a route that ends in the candidate's leg, None if that route is blocked or turns too sharply."""
    a, leg = candidate.approach, candidate.leg
    cells, graph_cost, expanded = astar(
        tmap.cost,
        tuple(plan.cells[0]),
        leg.start_cell,
        resolution=tmap.grid.resolution,
        direction_cost=direction_cost,
        no_climb=no_climb,
    )
    raw = np.vstack([np.column_stack(tmap.cell_to_world(*cells.T)), a.leg_start_xy])
    shortcut, to_leg = smooth_path(tmap, raw)
    path = np.vstack([to_leg, resample_polyline(np.vstack([a.leg_start_xy, a.stop_xy]), SPACING_M)[1:]])
    cost = path_cost(tmap, path)
    max_turn_deg = min(cfg.max_steep_turn_deg, cfg.max_junction_deg) if leg.steep_start else cfg.max_junction_deg
    if math.isinf(cost) or _turn_onto(to_leg, candidate.direction, cfg.lookahead_m) > max_turn_deg:
        return None
    route = replace(
        plan,
        goal_snapped_xy=a.stop_xy.copy(),
        goal_snap_m=float(np.linalg.norm(a.stop_xy - plan.goal_xy)),
        cells=cells,
        raw_xy=np.vstack([raw, a.stop_xy]),
        shortcut_xy=np.vstack([shortcut, a.stop_xy]),
        path_xy=path,
        path_z=tmap.height_at(path),
        graph_cost=graph_cost + leg.cost,
        path_cost=cost,
        expanded=expanded,
        approach=a,
    )
    flaws = f" ({', '.join(a.flaws)})" if a.flaws else ""
    route.message = (
        f"path {route.length_m:.1f} m (A* {route.raw_length_m:.1f} m, {expanded} nodes expanded); approach: "
        f"stops {a.stand_off_m:.2f} m from the person's footprint, {route.goal_snap_m:.2f} m from their centre at "
        f"{a.bearing_deg:.0f} deg, facing them at the end of a {a.leg_m:.1f} m straight leg{flaws}"
    )
    return route


def plan_approach(
    tmap: TraversabilityMap,
    start_xy: ArrayLike,
    goal: Footprint,
    *,
    face_xy: ArrayLike | None = None,
    cfg: ApproachCfg | None = None,
    max_goal_snap_m: float = 2.5,
    max_start_snap_m: float = 2.0,
) -> PlanResult:
    """Plan from ``start_xy`` to a stop beside the person whose footprint is ``goal``.

    ``face_xy`` is the unit vector their face looks along the ground, None if it does not or nobody knows. The stops
    are tried ring by ring, on each ring the cheapest first. If none of them works, the result is that of
    :func:`plan_path`, without an ``approach``.
    """
    cfg = cfg or ApproachCfg()
    centre = np.array([goal.x, goal.y])
    plan = plan_path(tmap, start_xy, centre, max_start_snap_m=max_start_snap_m, max_goal_snap_m=max_goal_snap_m)
    if not plan.success:
        return plan
    reach_cost = cost_to_come(tmap, tuple(plan.cells[0]))
    direction_cost, no_climb = direction_costs(tmap), no_climb_masks(tmap)
    bearings = [float(b) for b in np.radians(np.arange(0.0, 360.0 - 1e-9, cfg.bearing_step_deg))]
    farthest = max_goal_snap_m - cfg.goal_snap_margin_m + 1e-9  # a stop exactly there is kept
    for ring in count():
        stand_off = cfg.stand_off_m + ring * cfg.ring_step_m
        stops = [(b, stand_off_point(goal, b, stand_off)) for b in bearings]
        stops = [(b, stop) for b, stop in stops if np.linalg.norm(stop - centre) <= farthest]
        if not stops:
            return plan
        candidates = [_candidate(tmap, reach_cost, goal, face_xy, b, stop, cfg) for b, stop in stops]
        for candidate in sorted((c for c in candidates if c is not None), key=lambda c: c.cost):
            route = _plan_route(tmap, plan, candidate, cfg, direction_cost, no_climb)
            if route is not None:
                return route
