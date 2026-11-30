"""The final approach to a person: where the robot stops next to them, which way it faces, and how it gets there.

:func:`~drone_lab.teaming.planner.plan_path` sends the robot to the free cell nearest the person's centre: it stops
wherever that cell happens to be, facing wherever it came from. :func:`plan_approach` plans the end of the route:

1. **Stops.** Every ``bearing_step_deg`` around the person's planning footprint (the exact outline of a ground-truth
   person, or the pose-sized circle of a drone pin), the point ``stand_off_m`` from it. The robot stops there facing
   the footprint's centre. When no stop of that ring works, the next ring lies ``ring_step_m`` further out, as long
   as it has stops at least ``goal_snap_margin_m`` inside ``max_goal_snap_m`` of the centre.
2. **Leg.** The route ends on a straight leg towards the centre, ``leg_m`` long, so that the robot has turned onto it
   before the follower slows down for the stop (``leg_m`` = ``goal_slowdown_m`` + ``lookahead_m``). Where the ground
   within ``lookahead_m`` of the leg's start is too steep to turn on (``turn_slope_deg``), the leg grows by
   ``leg_step_m`` up to ``leg_max_m``; where the ``leg_m`` leg is blocked, a shorter one with a gentle start, down to
   ``leg_min_m``, will do.
3. **Rules.** The leg is free and obeys the climb limit in its direction of travel (a finite
   :func:`~drone_lab.teaming.planner.path_cost`), and the start can get to the leg's start; at the stop the ground
   is at most ``max_stop_slope_deg`` steep and falls towards the person by at most ``max_descent_deg``; over the
   leg's last ``goal_slowdown_m`` the slope across it is at most ``max_cross_slope_deg``; the route turns onto the
   leg by at most ``max_junction_deg``, or by ``max_steep_turn_deg`` where the leg starts on steep ground.
4. **Choice.** The stop of least cost: the cost to come to the leg's start (one Dijkstra on the A* graph, climb
   limit included: :func:`~drone_lab.teaming.planner.cost_to_come`) + the leg's path cost + ``w_side`` x
   :func:`side_cost` (in front of a person whose face looks along the ground, beside one lying on the back) +
   ``w_flaw`` per flaw (a steep start, a short leg).
5. **Route.** A* to the leg's start, shortcut and smoothed like any route, then the leg; the whole route needs a
   finite path cost, and the turn onto the leg is measured on it. The stops are tried cheapest first until one's
   route passes. A* comes to a leg's start the shortest way, so for a stop beyond the person, as seen from where
   the route comes from, it walks past them and would have to turn back onto the leg: the turn rule leaves such
   stops out, and the robot stops on its own side of the person, the side preference choosing among those.

Where no stop passes (all of them too steep, blocked, out of reach or too near the edge of the goal snap),
:func:`plan_approach` returns the plan of :func:`~drone_lab.teaming.planner.plan_path` as it is, with no approach.

World points are ``(x, y)`` [m]; bearings and headings are counter-clockwise from +x. numpy + scipy only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from .planner import (
    PlanResult,
    astar,
    cost_to_come,
    direction_costs,
    no_climb_masks,
    path_cost,
    plan_path,
    polyline_length,
    resample_polyline,
    smooth_path,
    snap_to_free,
)
from .traversability import Footprint, TraversabilityMap, points_in_polygon

__all__ = [
    "SHORT_LEG",
    "STEEP_START",
    "Approach",
    "ApproachCfg",
    "footprint_distance",
    "plan_approach",
    "side_cost",
    "stand_off_point",
]

STEEP_START = "steep_start"
"""Flaw: the leg starts on ground too steep to turn on (the route may turn onto it by ``max_steep_turn_deg`` only)."""
SHORT_LEG = "short_leg"
"""Flaw: the leg is shorter than ``leg_m`` (that one is blocked), so the robot still turns while it slows down."""


@dataclass(frozen=True)
class ApproachCfg:
    """Where the robot stops next to the person and the leg it gets there on (:func:`plan_approach`)."""

    stand_off_m: float = 1.0
    """Distance from the stop to the person's planning footprint [m]. The custom quadruped's nose (0.445 m ahead of
    its centre) is then 0.555 m from the person, and at the stops of an approach the robots of the recorded walks
    crept at most 0.10 m towards the person during the 2 s hold (0.50-0.69 m at the free cell nearest a person on a
    slope that ``max_descent_deg`` refuses); a stop next to the 1.2 m circle of a lying person's drone pin is 2.2 m
    from the pin, 0.3 m inside the 2.5 m success radius."""
    bearing_step_deg: float = 10.0
    """Angle between the stops tried around the person [deg]: about a cell apart at the stops beside a lying person
    (1.3-1.4 m from the centre)."""
    ring_step_m: float = 0.25
    """How much further out the next ring of stops lies when no stop of a ring works [m] (a cell)."""
    goal_snap_margin_m: float = 0.25
    """How far inside ``max_goal_snap_m`` every stop lies [m] (a cell). A walk is a success within the success radius
    (the goal snap, unless set apart) of the real person's centre at the end of the hold, and the stop is planned
    from the pin: a stop on the fourth ring of a standing person's drone pin, 2.45 m from the pin, left all 32 robots
    2.52-2.55 m from the person. In the recorded walks the robots ended up to 0.16 m further from the real person
    than the stop lay from the planning centre (up to 0.10 m on a drone pin, 0.06 m of it the pin's own error; the
    person pins of the recorded mission are 0.03-0.18 m off). The margin covers the largest of each, not both at
    once: more than 0.3 m would leave a lying person's drone pin without a stop."""
    leg_m: float = 2.0
    """Length of the straight leg the route ends on [m]: ``goal_slowdown_m`` + ``lookahead_m``, so the robot has
    turned onto the leg before it slows down for the stop."""
    leg_max_m: float = 4.0
    """Longest leg [m]: a leg that starts on steep ground grows towards this length until its start is gentle."""
    leg_min_m: float = 0.8
    """Shortest leg [m] (the look-ahead), for a stop whose ``leg_m`` leg is blocked."""
    leg_step_m: float = 0.4
    """Step between the leg lengths tried [m]: longer ones from ``leg_m`` up to ``leg_max_m``, shorter ones down to
    ``leg_min_m``."""
    lookahead_m: float = 0.8
    """The follower's look-ahead [m] (:attr:`~drone_lab.teaming.follower.FollowerCfg.lookahead_m`): the robot turns
    onto the leg within about this distance of its start, and the turn is measured over this much of the route."""
    goal_slowdown_m: float = 1.2
    """The follower's slow-down before the stop [m]
    (:attr:`~drone_lab.teaming.follower.FollowerCfg.goal_slowdown_m`)."""
    turn_slope_deg: float = 17.0
    """Ground this steep or steeper within ``lookahead_m`` of the leg's start makes it a steep start [deg]: turning
    on ground of 17 deg and steeper is what makes the policy run away downhill (the teaming README, "Steep ground
    along the fall line")."""
    max_stop_slope_deg: float = 17.0
    """Steepest ground at the stop [deg] (the same threshold): the robot stands and holds there."""
    max_descent_deg: float = 10.0
    """Steepest fall of the ground towards the person at the stop [deg]: where a drone map's route came down the
    crater wall to the person and stopped on 18.3 deg, the robots crept 0.16-0.50 m towards them during the hold."""
    max_cross_slope_deg: float = 15.0
    """Steepest slope across the leg over its last ``goal_slowdown_m`` [deg]: where the robot slows down across a
    slope it drifts downhill (on a drone map's route that ran across the crater wall the robots ended beside the
    person's legs: the teaming README, "The robots")."""
    max_junction_deg: float = 90.0
    """Largest turn from the route onto the leg [deg]: the robot makes it while it walks, never on the spot."""
    max_steep_turn_deg: float = 20.0
    """Largest turn onto a leg that starts on steep ground [deg]."""
    w_side: float = 5.0
    """Weight of :func:`side_cost` [m of flat walking]: the stop on the preferred side wins unless it costs this much
    more to get to. On the people of SAR sites 0-9 it moves 13 of 53 stops, none of them by more than 1 m of route
    (a weight of 10: 18 stops, up to 1.8 m)."""
    w_flaw: float = 20.0
    """Cost of each flaw (:data:`STEEP_START`, :data:`SHORT_LEG`) [m of flat walking]: among the stops of one ring, a
    flawed leg must save this much to be chosen over a clean one. The rings do not compete: the innermost ring with a
    stop that passes is taken, so a flawed leg there wins over every clean one further out."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass
class Approach:
    """The end of a route planned by :func:`plan_approach`: the stop, the heading there and the leg before it."""

    stop_xy: np.ndarray
    """Where the robot stops (2,) [m]: the last point of the route."""
    yaw: float
    """Heading at the stop [rad]: along the leg, facing the centre of the person's footprint."""
    leg_start_xy: np.ndarray
    """Where the straight leg the route ends on begins (2,) [m]."""
    leg_m: float
    """Length of that leg [m]."""
    bearing_deg: float
    """Where the stop lies seen from the person's centre [deg, world frame, 0-360]."""
    stand_off_m: float
    """Distance from the stop to the person's planning footprint [m]."""
    side_cost: float
    """:func:`side_cost` of the stop, in [0, 1] (0: the preferred side)."""
    flaws: list[str] = field(default_factory=list)
    """:data:`STEEP_START` or :data:`SHORT_LEG`; empty for a clean leg."""

    def to_dict(self) -> dict:
        """The approach as plain JSON types."""

        def pt(a) -> list[float]:
            return [round(float(v), 4) for v in np.asarray(a).ravel()[:2]]

        return {
            "stop_xy": pt(self.stop_xy),
            "yaw": round(float(self.yaw), 4),
            "leg_start_xy": pt(self.leg_start_xy),
            "leg_m": round(float(self.leg_m), 3),
            "bearing_deg": round(float(self.bearing_deg), 2),
            "stand_off_m": round(float(self.stand_off_m), 3),
            "side_cost": round(float(self.side_cost), 4),
            "flaws": [str(f) for f in self.flaws],
        }


# ------------------------------------------------------------------------------------------------- geometry
def footprint_distance(goal: Footprint, xy: ArrayLike) -> np.ndarray:
    """Distance of points (N, 2) to a footprint (its polygon, else its circle) [m]; 0 inside."""
    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    if goal.polygon is None:
        return np.maximum(np.linalg.norm(pts - [goal.x, goal.y], axis=1) - goal.radius, 0.0)
    poly = np.asarray(goal.polygon, dtype=float).reshape(-1, 2)
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.einsum("nkj,kj->nk", pts[:, None, :] - a[None], ab) / np.maximum(np.einsum("kj,kj->k", ab, ab), 1e-18)
    nearest = a[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    d = np.min(np.linalg.norm(pts[:, None, :] - nearest, axis=2), axis=1)
    inside = points_in_polygon(pts[:, 0], pts[:, 1], poly)
    return np.where(inside, 0.0, d)


def stand_off_point(goal: Footprint, bearing_rad: float, distance_m: float) -> np.ndarray:
    """The point (2,) [m] at ``bearing_rad`` seen from the footprint's centre that lies ``distance_m`` from the
    footprint. The centre lies inside the footprint (a box outline or a circle), so going out along the bearing the
    distance to it only grows: for an outline, the point is found by bisection."""
    c = np.array([goal.x, goal.y], dtype=float)
    u = np.array([math.cos(bearing_rad), math.sin(bearing_rad)])
    if goal.polygon is None:
        return c + (goal.radius + distance_m) * u
    far = float(np.max(np.linalg.norm(np.asarray(goal.polygon, dtype=float) - c, axis=1)))
    lo, hi = 0.0, far + distance_m + 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if footprint_distance(goal, c + mid * u)[0] < distance_m:
            lo = mid
        else:
            hi = mid
    return c + hi * u


def _long_axis(polygon) -> float:
    """Direction of the longest edge of an outline [rad]: the length of a body lying in it."""
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    edges = np.roll(poly, -1, axis=0) - poly
    e = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    return math.atan2(e[1], e[0])


def side_cost(bearing_rad: float, goal: Footprint, face_xy: ArrayLike | None = None) -> float:
    """How far a stop at ``bearing_rad`` (seen from the person's centre) is from the side to approach them from, in
    [0, 1] (0: the best side).

    * The person's face looks along the ground (``face_xy``: sitting, standing, lying on the side): ``(1 - cos phi)
      / 2`` for the angle ``phi`` between the bearing and that direction, 0 in front of the face (the person sees
      the robot come, and the robot faces them), 1 behind their head.
    * No such direction, but an outline (a person lying on the back, whose face looks up): ``cos^2`` of the angle
      between the bearing and the outline's long axis, 0 beside the body, 1 at the head or the feet.
    * Neither (a drone pin, a circle): 0 for every side.
    """
    if face_xy is not None:
        f = np.asarray(face_xy, dtype=float).ravel()
        return 0.5 * (1.0 - math.cos(bearing_rad - math.atan2(f[1], f[0])))
    if goal.polygon is not None:
        return math.cos(bearing_rad - _long_axis(goal.polygon)) ** 2
    return 0.0


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ----------------------------------------------------------------------------------------------- the ground
def _gradient_at(tmap: TraversabilityMap, xy: np.ndarray) -> np.ndarray:
    """Plane-fit gradient (N, 2) at world points (nearest cell; 0 where unknown or without a gradient)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if tmap.gradient is None:
        return np.zeros((len(xy), 2))
    g = np.column_stack([tmap.sample(tmap.gradient[0], xy), tmap.sample(tmap.gradient[1], xy)])
    return np.nan_to_num(g, nan=0.0)


def _max_slope_near(tmap: TraversabilityMap, xy: np.ndarray, radius_m: float) -> float:
    """Steepest slope [deg] of the cells whose centres lie within ``radius_m`` of ``xy`` (and of ``xy``'s own cell)."""
    g = tmap.grid
    res = g.resolution
    x, y = float(xy[0]), float(xy[1])
    ix0 = max(0, int(math.floor((x - radius_m - g.x_min) / res)))
    ix1 = min(g.nx, int(math.ceil((x + radius_m - g.x_min) / res)) + 1)
    iy0 = max(0, int(math.floor((y - radius_m - g.y_min) / res)))
    iy1 = min(g.ny, int(math.ceil((y + radius_m - g.y_min) / res)) + 1)
    own = tmap.sample(tmap.slope_deg, np.array([[x, y]]))
    if ix0 >= ix1 or iy0 >= iy1:
        return float(np.nan_to_num(own[0], nan=0.0))
    cx, cy = tmap.cell_to_world(np.arange(iy0, iy1)[:, None], np.arange(ix0, ix1)[None, :])
    near = (cx - x) ** 2 + (cy - y) ** 2 <= radius_m**2
    values = np.concatenate([tmap.slope_deg[iy0:iy1, ix0:ix1][near], own])
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else 0.0


def _cross_slope_deg(tmap: TraversabilityMap, a: np.ndarray, b: np.ndarray) -> float:
    """Steepest slope across the direction of the segment ``a -> b`` along it [deg]."""
    length = float(np.linalg.norm(b - a))
    if length < 1e-9:
        return 0.0
    u = (b - a) / length
    n = max(2, int(math.ceil(length / (0.25 * tmap.grid.resolution))) + 1)
    g = _gradient_at(tmap, a + np.linspace(0.0, 1.0, n)[:, None] * (b - a))
    return float(np.degrees(np.arctan(np.max(np.abs(g[:, 1] * u[0] - g[:, 0] * u[1])))))


def _turn_onto(head: np.ndarray, direction: np.ndarray, over_m: float) -> float:
    """Angle between the route's direction over its last ``over_m`` and ``direction`` [deg] (0 for no route)."""
    head = np.asarray(head, dtype=float).reshape(-1, 2)
    length = polyline_length(head)
    if length < 1e-6:
        return 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(head, axis=0), axis=1))])
    at = max(0.0, length - over_m)
    back = np.array([np.interp(at, s, head[:, 0]), np.interp(at, s, head[:, 1])])
    d = head[-1] - back
    if np.linalg.norm(d) < 1e-6:
        return 0.0
    return abs(math.degrees(_wrap(math.atan2(d[1], d[0]) - math.atan2(direction[1], direction[0]))))


# ----------------------------------------------------------------------------------------------- the search
@dataclass
class _Candidate:
    """A stop and its leg that passed the rules of the stop and of the leg, with what choosing it costs."""

    bearing: float
    """Where the stop lies seen from the person's centre [rad]."""
    stop: np.ndarray
    direction: np.ndarray
    """Unit vector along the leg, towards the person's centre."""
    leg_start: np.ndarray
    leg_start_cell: tuple[int, int]
    leg_m: float
    leg_cost: float
    """:func:`~drone_lab.teaming.planner.path_cost` of the leg."""
    stand_off_m: float
    side: float
    flaws: list[str]
    score: float
    """Cost to come to the leg's start + the leg's cost + the side and flaw terms."""


@dataclass
class _Route:
    """The route of a candidate: A* to the leg's start, smoothed, then the leg."""

    cells: np.ndarray
    raw: np.ndarray
    """A* path through the cell centres [m]."""
    shortcut: np.ndarray
    """After the shortcuts, ending at the leg's start [m]."""
    path: np.ndarray
    graph_cost: float
    """A* cost to the leg's start."""
    path_cost: float
    expanded: int


def _leg_lengths(cfg: ApproachCfg) -> tuple[list[float], list[float]]:
    """The leg lengths to try [m]: ``leg_m`` and the longer ones up to ``leg_max_m``, and the shorter ones down to
    ``leg_min_m`` (longest first)."""
    step = max(cfg.leg_step_m, 1e-3)
    n_longer = int(math.floor((cfg.leg_max_m - cfg.leg_m) / step + 1e-9))
    n_shorter = int(math.floor((cfg.leg_m - cfg.leg_min_m) / step + 1e-9))
    longer = [round(cfg.leg_m + k * step, 9) for k in range(max(n_longer, 0) + 1)]
    shorter = [round(cfg.leg_m - k * step, 9) for k in range(1, max(n_shorter, 0) + 1)]
    return longer, shorter


def _candidate(
    tmap: TraversabilityMap,
    come: np.ndarray,
    goal: Footprint,
    face_xy: ArrayLike | None,
    bearing: float,
    stop: np.ndarray,
    cfg: ApproachCfg,
) -> _Candidate | None:
    """The stop at ``bearing`` with its leg, or None when a rule refuses the stop or every leg it could end."""
    to_centre = np.array([goal.x, goal.y], dtype=float) - stop
    if np.linalg.norm(to_centre) < 1e-9:
        return None
    u = to_centre / np.linalg.norm(to_centre)
    # the stop: not too steep, and not falling towards the person (off the map or unknown counts as steep)
    if float(np.nan_to_num(tmap.sample(tmap.slope_deg, stop[None])[0], nan=90.0)) > cfg.max_stop_slope_deg:
        return None
    rise = float(_gradient_at(tmap, stop[None])[0] @ u)
    if math.degrees(math.atan(max(0.0, -rise))) > cfg.max_descent_deg:
        return None

    def free_leg(length: float):
        """``(start, start cell, cost)`` of the leg of this length, or None when it is blocked: its start is off the
        map or out of reach, or the leg crosses a no-go cell or climbs more steeply than the limit."""
        start = stop - length * u
        iy, ix, inside = tmap.world_to_cell(np.array([start[0]]), np.array([start[1]]))
        if not inside[0] or not math.isfinite(come[iy[0], ix[0]]):
            return None
        cost = path_cost(tmap, np.vstack([start, stop]))
        return (start, (int(iy[0]), int(ix[0])), cost) if math.isfinite(cost) else None

    def steep(start: np.ndarray) -> bool:
        return _max_slope_near(tmap, start, cfg.lookahead_m) >= cfg.turn_slope_deg

    longer, shorter = _leg_lengths(cfg)
    chosen, flaws = None, []
    for length in longer:  # the first leg whose start is gentle, else the longest free one
        found = free_leg(length)
        if found is None:
            break
        chosen, flaws = (length, *found), ([STEEP_START] if steep(found[0]) else [])
        if not flaws:
            break
    if chosen is None:  # the leg_m leg is blocked: a shorter one with a gentle start
        for length in shorter:
            found = free_leg(length)
            if found is not None and not steep(found[0]):
                chosen, flaws = (length, *found), [SHORT_LEG]
                break
    if chosen is None:
        return None
    length, start, cell, cost = chosen
    # the robot slows down for the stop over the leg's end: across a slope it would drift downhill there
    slow = min(cfg.goal_slowdown_m, length)
    if _cross_slope_deg(tmap, stop - slow * u, stop) > cfg.max_cross_slope_deg:
        return None
    side = side_cost(bearing, goal, face_xy)
    return _Candidate(
        bearing=bearing,
        stop=stop,
        direction=u,
        leg_start=start,
        leg_start_cell=cell,
        leg_m=length,
        leg_cost=cost,
        stand_off_m=float(footprint_distance(goal, stop[None])[0]),
        side=side,
        flaws=flaws,
        score=float(come[cell]) + cost + cfg.w_side * side + cfg.w_flaw * len(flaws),
    )


def plan_approach(
    tmap: TraversabilityMap,
    start_xy: ArrayLike,
    goal: Footprint,
    *,
    face_xy: ArrayLike | None = None,
    cfg: ApproachCfg | None = None,
    max_goal_snap_m: float = 2.5,
    max_start_snap_m: float = 2.0,
    spacing: float = 0.1,
) -> PlanResult:
    """Plan from ``start_xy`` [m] to a stop next to the person of planning footprint ``goal`` (see the module
    docstring).

    Args:
        tmap: The map, with the person's footprint among its no-go cells.
        start_xy: Where the robot starts [m].
        goal: The person's planning footprint: the exact outline of a ground-truth person, or the pose-sized circle
            of a drone pin. Its centre is the goal, and the robot faces it at the stop.
        face_xy: Unit vector the person's face looks along the ground (world frame,
            :attr:`~drone_lab.teaming.inputs.Pin.face_xy`), or None (:func:`side_cost`).
        cfg: The stops, the leg and their rules (default: :class:`ApproachCfg`).
        max_goal_snap_m: The goal snap [m], which is the walk's success radius unless that is set apart: every stop
            lies ``cfg.goal_snap_margin_m`` inside it, seen from the person's centre, and the
            :func:`~drone_lab.teaming.planner.plan_path` fallback snaps its goal within it.
        max_start_snap_m: Farthest the start may move to a free cell [m].
        spacing: Spacing of the route's points [m].

    Returns:
        With a stop that passes the rules, a :class:`~drone_lab.teaming.planner.PlanResult` whose route ends with the
        straight leg (resampled at ``spacing``, its last point exactly the stop), with its
        :attr:`~drone_lab.teaming.planner.PlanResult.approach` set and ``goal_snapped_xy`` / ``goal_snap_m`` holding
        the stop. Without one, or when no route reaches the person at all, the result of
        :func:`~drone_lab.teaming.planner.plan_path` to the footprint's centre, unchanged.
    """
    cfg = cfg or ApproachCfg()
    centre = np.array([goal.x, goal.y], dtype=float)
    plan = plan_path(
        tmap, start_xy, centre, max_start_snap_m=max_start_snap_m, max_goal_snap_m=max_goal_snap_m, spacing=spacing
    )
    if not plan.success:
        return plan
    start = np.asarray(start_xy, dtype=float).ravel()[:2]
    iy, ix, _ = tmap.world_to_cell(np.array([start[0]]), np.array([start[1]]))
    start_cell, _ = snap_to_free(np.isfinite(tmap.cost), (int(iy[0]), int(ix[0])))  # plan_path's start cell
    come = cost_to_come(tmap, start_cell)
    direction_cost, no_climb = direction_costs(tmap), no_climb_masks(tmap)
    bearings = np.radians(np.arange(0.0, 360.0 - 1e-9, cfg.bearing_step_deg))
    farthest = max_goal_snap_m - cfg.goal_snap_margin_m + 1e-9  # a stop exactly the margin inside is kept
    ring = 0
    while True:
        distance = cfg.stand_off_m + ring * cfg.ring_step_m
        stops = [(float(b), stand_off_point(goal, float(b), distance)) for b in bearings]
        stops = [(b, p) for b, p in stops if np.linalg.norm(p - centre) <= farthest]
        if not stops:
            return plan
        candidates = [_candidate(tmap, come, goal, face_xy, b, p, cfg) for b, p in stops]
        for c in sorted((c for c in candidates if c is not None), key=lambda c: c.score):
            route = _route(tmap, start_cell, c, cfg, spacing, direction_cost, no_climb)
            if route is not None:
                return _approach_plan(tmap, plan, c, route, centre)
        if cfg.ring_step_m <= 0.0:
            return plan
        ring += 1


def _route(
    tmap: TraversabilityMap,
    start_cell: tuple[int, int],
    c: _Candidate,
    cfg: ApproachCfg,
    spacing: float,
    direction_cost: np.ndarray | None,
    no_climb: np.ndarray | None,
) -> _Route | None:
    """A* to the leg's start, smoothed, then the leg; None when the route is not free or turns onto the leg more
    sharply than the rules allow."""
    cells, graph_cost, expanded = astar(
        tmap.cost,
        start_cell,
        c.leg_start_cell,
        resolution=tmap.grid.resolution,
        direction_cost=direction_cost,
        no_climb=no_climb,
    )
    if len(cells) == 0:  # the leg's start has a finite cost to come, so A* gets there: kept as a guard
        return None
    cx, cy = tmap.cell_to_world(cells[:, 0], cells[:, 1])
    raw = np.column_stack([cx, cy])
    shortcut, head = smooth_path(tmap, np.vstack([raw, c.leg_start]), spacing=spacing)
    leg = resample_polyline(np.vstack([c.leg_start, c.stop]), spacing)
    path = np.vstack([head, leg[1:]])
    cost = path_cost(tmap, path)
    if not math.isfinite(cost):
        return None
    turn = _turn_onto(head, c.direction, cfg.lookahead_m)
    if turn > cfg.max_junction_deg or (STEEP_START in c.flaws and turn > cfg.max_steep_turn_deg):
        return None
    return _Route(cells, raw, shortcut, path, graph_cost, cost, expanded)


def _approach_plan(
    tmap: TraversabilityMap, plan: PlanResult, c: _Candidate, route: _Route, centre: np.ndarray
) -> PlanResult:
    """The plan of the route that ends with the candidate's leg (the start and the goal as ``plan`` has them)."""
    approach = Approach(
        stop_xy=c.stop.copy(),
        yaw=math.atan2(c.direction[1], c.direction[0]),
        leg_start_xy=c.leg_start.copy(),
        leg_m=c.leg_m,
        bearing_deg=math.degrees(c.bearing) % 360.0,
        stand_off_m=c.stand_off_m,
        side_cost=c.side,
        flaws=list(c.flaws),
    )
    res = PlanResult(
        success=True,
        message="",
        start_xy=plan.start_xy,
        goal_xy=plan.goal_xy,
        start_snapped_xy=plan.start_snapped_xy,
        goal_snapped_xy=c.stop.copy(),
        start_snap_m=plan.start_snap_m,
        goal_snap_m=float(np.linalg.norm(c.stop - centre)),
        cells=route.cells,
        raw_xy=np.vstack([route.raw, c.leg_start, c.stop]),
        shortcut_xy=np.vstack([route.shortcut, c.stop]),
        path_xy=route.path,
        path_z=tmap.height_at(route.path),
        graph_cost=route.graph_cost + c.leg_cost,
        path_cost=route.path_cost,
        expanded=route.expanded,
        approach=approach,
    )
    flaws = f" ({', '.join(c.flaws)})" if c.flaws else ""
    res.message = (
        f"path {res.length_m:.1f} m (A* {res.raw_length_m:.1f} m, {route.expanded} nodes expanded); approach: "
        f"stops {c.stand_off_m:.2f} m from the person's footprint, {res.goal_snap_m:.2f} m from their centre at "
        f"{approach.bearing_deg:.0f} deg, facing them at the end of a {c.leg_m:.1f} m straight leg{flaws}"
    )
    return res
