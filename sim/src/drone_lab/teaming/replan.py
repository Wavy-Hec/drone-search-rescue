"""Re-planning: watch the route ahead on a map that changes, and plan again when it is blocked (numpy + scipy).

The robot's own map (:mod:`.online_map`) changes while it walks, and the cost map with it
(:class:`~drone_lab.teaming.traversability.IncrementalTraversability`). :class:`Replanner` checks the stretch of
the route the robot is about to walk, :attr:`ReplanCfg.horizon_m` ahead of its progress:

* **blocked**: a point of the stretch now lies on a no-go cell, or (with a climb limit) a step of it now rises more
  steeply than the limit. The route was planned on free cells, so the map changed there: an obstacle the drone's
  map did not have, or ground that turned out steeper than the drone saw.
* **costlier**: the stretch costs more than :attr:`ReplanCfg.cost_increase` above what it cost when the route was
  planned (:func:`route_cost_profile`, the planner's own cost along the route).

A new plan (A* from where the robot thinks it is to the person, with the start and goal snapping of the first
plan, or the caller's own planner, e.g. one whose route ends in an approach to the person) needs
:attr:`ReplanCfg.confirmations` such checks in a row (hysteresis: one odd map update does not throw a route away)
and at least :attr:`ReplanCfg.min_interval_s` since the last plan of that robot (rate limit, also after a plan that
failed). Over the end of a route nothing is re-planned: the robot is stopping next to the person. That is its last
:attr:`ReplanCfg.final_approach_m`, or the straight leg the route ends in when that is longer (a route that ends in
an approach to the person, :attr:`~.planner.PlanResult.approach`): on the leg the robot has turned to face the
person, and a new plan could send it round to another stop. A route that gets cheaper is never re-planned; a failed
plan keeps the old route.

World points are ``(x, y)`` [m]; times [s].
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from .planner import PlanResult, plan_path
from .traversability import TraversabilityMap

__all__ = ["PlanFn", "ReplanCfg", "ReplanEvent", "Replanner", "route_cost_profile"]

PlanFn = Callable[[TraversabilityMap, np.ndarray], PlanResult]
"""``(cost map, start (2,) [m]) -> plan``: how a robot plans a new route on its map from where it is."""


@dataclass(frozen=True)
class ReplanCfg:
    """When a robot plans its route again."""

    horizon_m: float = 6.0
    """How far ahead of the robot the route is checked [m] (about the range of the robot's map)."""

    cost_increase: float = 0.5
    """The route ahead is also given up when it costs this fraction more than when it was planned (0.5: +50 %)."""

    confirmations: int = 2
    """Checks in a row that must find the route ahead blocked or too costly before the robot plans again."""

    min_interval_s: float = 2.0
    """Least time between two plans of one robot [s]."""

    final_approach_m: float = 1.0
    """No new plan once the robot is this close to the end of its route (along it) [m], or on the route's final leg
    when that is longer."""

    max_start_snap_m: float = 2.0
    """How far the start of a new plan may move to reach a free cell [m] (the robot may stand next to an obstacle
    it just found)."""

    max_goal_snap_m: float = 2.5
    """How far from the person the new route may end [m] (``--max_goal_snap``)."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass
class ReplanEvent:
    """One new plan (or an attempt) of a robot."""

    t: float
    """When [s]."""
    reason: str
    """``blocked`` or ``costlier``."""
    xy: tuple[float, float]
    """Where the robot planned from (its own idea of where it was) [m]."""
    progress_m: float
    """How far along the old route it was [m]."""
    blocked_at_m: float | None
    """For ``blocked``: how far ahead of the robot the first no-go point of the old route was [m]."""
    cost_ratio: float | None
    """Cost of the old route's stretch ahead now / when planned."""
    success: bool
    message: str
    length_m: float = 0.0
    """Length of the new route [m] (0 when the plan failed)."""

    def to_dict(self) -> dict:
        """JSON record."""
        return {
            "t": round(self.t, 2),
            "reason": self.reason,
            "xy": [round(float(v), 3) for v in self.xy],
            "progress_m": round(self.progress_m, 2),
            "blocked_at_m": None if self.blocked_at_m is None else round(self.blocked_at_m, 2),
            "cost_ratio": None if self.cost_ratio is None else round(self.cost_ratio, 3),
            "success": self.success,
            "message": self.message,
            "length_m": round(self.length_m, 2),
        }


def route_cost_profile(tmap: TraversabilityMap, xy: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The planner's cost along a polyline, point by point.

    Each step between two points costs its length times the mean cost of the cells under its ends, plus their
    cross-slope cost in its direction (as an A* move does).

    Returns:
        ``(cumulative cost (N,) at the points, blocked (N,))``: ``blocked`` marks the points on a no-go cell or off
        the grid, and, with a climb limit, the end of every step that now rises more steeply than the limit; the
        cumulative cost counts those steps as free.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    cost = tmap.sample(tmap.cost, xy, outside=np.inf)
    blocked = ~np.isfinite(cost)
    if len(xy) < 2:
        return np.zeros(len(xy)), blocked
    c = np.where(blocked, 0.0, cost)
    d = np.diff(xy, axis=0)
    length = np.linalg.norm(d, axis=1)
    u = np.zeros_like(d)
    ok = length > 1e-12
    u[ok] = d[ok] / length[ok, None]
    step = 0.5 * length * (c[:-1] + c[1:])
    if tmap.cfg.w_cross_slope > 0.0:
        step += 0.5 * length * (tmap.cross_slope_cost_at(xy[:-1], u) + tmap.cross_slope_cost_at(xy[1:], u))
    if tmap.climb_limited:
        # the rule of the planner's moves: what the robot has seen may have made a stretch too steep to climb
        blocked[1:] |= ok & (tmap.no_climb_at(xy[:-1], u) | tmap.no_climb_at(xy[1:], u))
    return np.concatenate([[0.0], np.cumsum(step)]), blocked


@dataclass
class _Route:
    xy: np.ndarray
    s: np.ndarray
    reference: np.ndarray
    """Cumulative cost at the points when the route was planned."""
    blocked_at_plan: np.ndarray
    """Points already on a no-go cell when the route was planned: a smoothed route may clip the corner of one. Only
    cells the robot's map closed since then count as blocking it."""
    final_leg_m: float = 0.0
    """Length of the straight leg the route ends in [m] (0: none)."""

    @property
    def length(self) -> float:
        return float(self.s[-1]) if len(self.s) else 0.0


class Replanner:
    """Watches one robot's route on its own map and plans a new one when the route ahead is blocked or got
    costlier (see the module docstring)."""

    def __init__(
        self,
        tmap: TraversabilityMap,
        route_xy: ArrayLike,
        goal_xy: ArrayLike,
        cfg: ReplanCfg | None = None,
        plan_fn: PlanFn | None = None,
        final_leg_m: float = 0.0,
    ):
        """
        Args:
            tmap: The robot's cost map; held, not copied, so it must be the map that is updated (e.g.
                :attr:`IncrementalTraversability.map <drone_lab.teaming.traversability.IncrementalTraversability>`).
            route_xy: The route the robot follows now [m].
            goal_xy: The person it walks to [m]: the default new plan goes there.
            cfg: When to plan again (default: :class:`ReplanCfg`).
            plan_fn: How a new route is planned, ``plan_fn(tmap, start_xy) -> PlanResult`` (e.g.
                :func:`~.approach.plan_approach`, whose route ends in a straight leg to a stop next to the person;
                the caller hands that leg, :attr:`final_leg_m`, to the path follower with the route). None:
                :func:`~.planner.plan_path` from the start to ``goal_xy`` with the snapping limits of ``cfg``
                (:meth:`plan_to_goal`).
            final_leg_m: The straight leg ``route_xy`` ends in [m] (0: none), e.g. the ``approach.leg_m`` of its plan.
        """
        self.tmap = tmap
        self.goal_xy = np.asarray(goal_xy, dtype=float).ravel()[:2]
        self.cfg = cfg or ReplanCfg()
        self.plan_fn: PlanFn = plan_fn or self.plan_to_goal
        """Plans every new route."""
        self.events: list[ReplanEvent] = []
        """Every new plan and every attempt, in order."""
        self.checks = 0
        """Route checks so far."""
        self._strikes = 0
        self._last_plan_t = -math.inf
        self._route = self._make_route(route_xy, final_leg_m)

    @property
    def route_xy(self) -> np.ndarray:
        """The route the robot follows now [m]."""
        return self._route.xy

    @property
    def final_leg_m(self) -> float:
        """The straight leg the route the robot follows now ends in [m] (0: none): the first route's, or the
        ``approach.leg_m`` of the plan that gave the route."""
        return self._route.final_leg_m

    @property
    def final_zone_m(self) -> float:
        """How much of the end of the route is never re-planned [m]: :attr:`ReplanCfg.final_approach_m`, or the
        route's final leg when that is longer."""
        return max(self.cfg.final_approach_m, self._route.final_leg_m)

    @property
    def replans(self) -> int:
        """New routes so far (failed attempts not counted)."""
        return sum(e.success for e in self.events)

    def plan_to_goal(self, tmap: TraversabilityMap, start_xy: ArrayLike) -> PlanResult:
        """The default new plan: A* from ``start_xy`` to :attr:`goal_xy`, the start and the goal snapped as far as
        :attr:`ReplanCfg.max_start_snap_m` and :attr:`ReplanCfg.max_goal_snap_m` allow."""
        c = self.cfg
        return plan_path(
            tmap, start_xy, self.goal_xy, max_start_snap_m=c.max_start_snap_m, max_goal_snap_m=c.max_goal_snap_m
        )

    def _make_route(self, xy: ArrayLike, final_leg_m: float) -> _Route:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        reference, blocked = route_cost_profile(self.tmap, xy)
        return _Route(xy, s, reference, blocked, float(final_leg_m))

    def check(self, progress_m: float) -> tuple[str, float | None, float | None]:
        """Look at the route ahead of ``progress_m``: ``(reason, blocked_at_m, cost_ratio)``, where ``reason`` is
        ``blocked``, ``costlier`` or empty (the route ahead is fine)."""
        r = self._route
        if len(r.xy) < 2:
            return "", None, None
        s0 = float(np.clip(progress_m, 0.0, r.length))
        s1 = min(s0 + self.cfg.horizon_m, r.length)
        i0 = int(np.clip(np.searchsorted(r.s, s0, side="right") - 1, 0, len(r.s) - 1))
        i1 = int(np.clip(np.searchsorted(r.s, s1, side="left"), i0, len(r.s) - 1))
        cumulative, blocked = route_cost_profile(self.tmap, r.xy[i0 : i1 + 1])
        blocked &= ~r.blocked_at_plan[i0 : i1 + 1]
        if blocked.any():
            first = i0 + int(np.argmax(blocked))
            return "blocked", max(0.0, float(r.s[first]) - s0), None
        planned = float(r.reference[i1] - r.reference[i0])
        now = float(cumulative[-1])
        ratio = now / planned if planned > 1e-9 else None
        if ratio is not None and ratio > 1.0 + self.cfg.cost_increase:
            return "costlier", None, ratio
        return "", None, ratio

    def step(self, robot_xy: ArrayLike, progress_m: float, t: float) -> PlanResult | None:
        """Check the route ahead and plan again if it is time to.

        Args:
            robot_xy: Where the robot is (or thinks it is) [m]: a new plan starts there.
            progress_m: How far along the current route it is [m] (the path follower's progress).
            t: Time [s].

        Returns:
            The new plan when one was made and succeeded (its ``path_xy`` is the new route, and its approach, if any,
            gives the route's :attr:`final_leg_m`), else None.
        """
        c = self.cfg
        self.checks += 1
        if self._route.length - progress_m <= self.final_zone_m:
            self._strikes = 0
            return None
        reason, blocked_at, ratio = self.check(progress_m)
        if not reason:
            self._strikes = 0
            return None
        self._strikes += 1
        if self._strikes < c.confirmations or t - self._last_plan_t < c.min_interval_s:
            return None
        xy = np.asarray(robot_xy, dtype=float).ravel()[:2]
        plan = self.plan_fn(self.tmap, xy)
        self._last_plan_t = t
        self._strikes = 0
        event = ReplanEvent(
            t=float(t),
            reason=reason,
            xy=(float(xy[0]), float(xy[1])),
            progress_m=float(progress_m),
            blocked_at_m=blocked_at,
            cost_ratio=ratio,
            success=plan.success,
            message=plan.message,
            length_m=plan.length_m if plan.success else 0.0,
        )
        self.events.append(event)
        if not plan.success:
            return None
        self._route = self._make_route(plan.path_xy, 0.0 if plan.approach is None else plan.approach.leg_m)
        return plan
