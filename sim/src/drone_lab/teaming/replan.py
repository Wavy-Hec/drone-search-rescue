"""Plan a new route when the robot's own map shows that the one it follows is blocked or got too costly ahead."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from drone_lab.paths import cumulative_length

from .planner import PlanResult, plan_path
from .polyline import steps
from .traversability import TraversabilityMap

PlanFn = Callable[[TraversabilityMap, np.ndarray], PlanResult]  # (cost map, start (2,) [m]) -> plan


@dataclass(frozen=True)
class ReplanCfg:
    horizon_m: float = 6.0  # how far ahead the route is checked, about the range of the robot's map
    cost_increase: float = 0.5  # the route is too costly at this much more than when it was planned (0.5: +50 %)
    confirmations: int = 2  # bad checks in a row before a new plan, so that one odd map update does not count
    min_interval_s: float = 2.0  # between two plans, also after a failed one
    final_approach_m: float = 1.0  # no new plan this close to the end of the route
    max_start_snap_m: float = 2.0  # the robot may stand next to an obstacle it just found
    max_goal_snap_m: float = 2.5  # how far from the person a new route may end


@dataclass
class ReplanEvent:
    """One new plan, or an attempt that failed."""

    t: float  # [s]
    reason: str  # blocked or costlier
    xy: tuple[float, float]  # where the robot thought it was
    progress_m: float  # along the old route
    blocked_at_m: float | None  # distance to the first blocked point
    cost_ratio: float | None  # cost of the stretch ahead, now over when it was planned
    success: bool
    message: str
    length_m: float = 0.0  # of the new route

    def to_dict(self) -> dict:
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
    """The planner's cost from the start of a route to each of its points ``(N,)``, and which points are blocked.

    Blocked are points on a no-go cell or off the grid, and the ends of steps too steep to climb. No-go cells add
    nothing to the cost.
    """
    xy = np.asarray(xy, dtype=float)
    cost = tmap.sample(tmap.cost, xy, outside=np.inf)
    blocked = ~np.isfinite(cost)
    cost[blocked] = 0.0
    length, direction = steps(xy)
    start, end = xy[:-1], xy[1:]
    step_cost = 0.5 * length * (cost[:-1] + cost[1:])
    step_cost += 0.5 * length * (tmap.cross_slope_cost_at(start, direction) + tmap.cross_slope_cost_at(end, direction))
    blocked[1:] |= tmap.no_climb_at(start, direction) | tmap.no_climb_at(end, direction)
    return np.concatenate([[0.0], np.cumsum(step_cost)]), blocked


class _Route:
    """A route and what the map said about it when it was planned."""

    def __init__(self, tmap: TraversabilityMap, xy: ArrayLike, final_leg_m: float):
        self.xy = np.asarray(xy, dtype=float)
        self.s = cumulative_length(self.xy)
        # a smoothed route may clip the corner of a no-go cell: only what gets blocked later counts
        self.cost, self.blocked = route_cost_profile(tmap, self.xy)
        self.final_leg_m = final_leg_m

    @property
    def length_m(self) -> float:
        return float(self.s[-1])


class Replanner:
    """Watches the route of one robot on its own cost map, which is held, not copied."""

    def __init__(
        self,
        tmap: TraversabilityMap,
        route_xy: ArrayLike,
        goal_xy: ArrayLike,
        cfg: ReplanCfg | None = None,
        plan_fn: PlanFn | None = None,
        final_leg_m: float = 0.0,
    ):
        """New routes come from ``plan_fn``, by default A* to ``goal_xy``. ``final_leg_m`` is the length of the
        straight leg at the end of ``route_xy`` (0: none)."""
        self.tmap = tmap
        self.goal_xy = np.asarray(goal_xy, dtype=float)
        self.cfg = cfg or ReplanCfg()
        self.plan_fn: PlanFn = plan_fn or self._plan_to_goal
        self.events: list[ReplanEvent] = []
        self._bad_checks = 0  # in a row
        self._last_plan_t = -math.inf
        self._route = _Route(tmap, route_xy, final_leg_m)

    @property
    def route_xy(self) -> np.ndarray:
        """The route the robot follows now."""
        return self._route.xy

    @property
    def final_leg_m(self) -> float:
        """Length of the straight leg at the end of that route (0: none)."""
        return self._route.final_leg_m

    @property
    def final_zone_m(self) -> float:
        """The end of the route where nothing is planned again: on the leg the robot already faces the person, and a
        new plan could send it round to another stop."""
        return max(self.cfg.final_approach_m, self.final_leg_m)

    @property
    def replans(self) -> int:
        """New routes so far, without the failed attempts."""
        return sum(e.success for e in self.events)

    def _plan_to_goal(self, tmap: TraversabilityMap, start_xy: np.ndarray) -> PlanResult:
        return plan_path(
            tmap,
            start_xy,
            self.goal_xy,
            max_start_snap_m=self.cfg.max_start_snap_m,
            max_goal_snap_m=self.cfg.max_goal_snap_m,
        )

    def check(self, progress_m: float) -> tuple[str, float | None, float | None]:
        """Look at the route ahead of ``progress_m``: ``(reason for a new plan or "", blocked_at_m, cost_ratio)``."""
        r = self._route
        here = float(np.clip(progress_m, 0.0, r.length_m))
        first = int(np.searchsorted(r.s, here, side="right")) - 1
        last = int(np.searchsorted(r.s, min(here + self.cfg.horizon_m, r.length_m)))
        ahead = np.s_[first : last + 1]
        cost, blocked = route_cost_profile(self.tmap, r.xy[ahead])
        blocked &= ~r.blocked[ahead]
        if blocked.any():
            return "blocked", max(0.0, float(r.s[ahead][blocked][0]) - here), None
        planned = float(r.cost[last] - r.cost[first])
        if planned <= 1e-9:
            return "", None, None
        ratio = float(cost[-1]) / planned
        return "costlier" if ratio > 1.0 + self.cfg.cost_increase else "", None, ratio

    def step(self, robot_xy: ArrayLike, progress_m: float, t: float) -> PlanResult | None:
        """Check the route at time ``t`` [s] and plan again from ``robot_xy`` if it is time to.

        Returns the new plan if there is one. After a failed plan the old route stays.
        """
        if self._route.length_m - progress_m <= self.final_zone_m:
            self._bad_checks = 0
            return None
        reason, blocked_at, ratio = self.check(progress_m)
        if not reason:
            self._bad_checks = 0
            return None
        self._bad_checks += 1
        if self._bad_checks < self.cfg.confirmations or t - self._last_plan_t < self.cfg.min_interval_s:
            return None

        xy = np.asarray(robot_xy, dtype=float)
        plan = self.plan_fn(self.tmap, xy)
        self._last_plan_t = t
        self._bad_checks = 0
        self.events.append(
            ReplanEvent(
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
        )
        if not plan.success:
            return None
        self._route = _Route(self.tmap, plan.path_xy, 0.0 if plan.approach is None else plan.approach.leg_m)
        return plan
