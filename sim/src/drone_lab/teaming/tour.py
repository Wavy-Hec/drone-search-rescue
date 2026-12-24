"""One route past several people: in which order to visit them, and the way from each stop to the next."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from .planner import PlanResult, json_xy, plan_path
from .polyline import SPACING_M
from .traversability import TraversabilityMap

HELD_KARP_MAX_GOALS = 12  # the exact search looks at n^2 2^n cases, about 600,000 for 12 goals


@dataclass
class TourResult:
    """A planned tour, or why there is none. Goals are named by their index in ``goals_xy``."""

    success: bool
    message: str
    start_xy: np.ndarray
    goals_xy: np.ndarray  # (N, 2) [m]
    order: list[int] = field(default_factory=list)  # the goals in visiting order
    unreachable: list[int] = field(default_factory=list)
    stranded: list[int] = field(default_factory=list)
    """Goals the start can reach but no order can include, because the robot could not climb back out of another one."""
    legs: list[PlanResult] = field(default_factory=list)  # one per goal in order, from the stop before it
    method: str = ""  # held_karp (the best order) or nearest_neighbour_2opt (a good one)

    @property
    def leg_lengths_m(self) -> list[float]:
        return [leg.length_m for leg in self.legs]

    @property
    def leg_costs(self) -> list[float]:
        return [leg.graph_cost for leg in self.legs]

    @property
    def length_m(self) -> float:
        return float(sum(self.leg_lengths_m))

    @property
    def cost(self) -> float:
        """What the order minimises: the A* costs of the legs."""
        return float(sum(self.leg_costs))

    def to_dict(self) -> dict:
        """JSON summary, without the paths."""
        return {
            "success": self.success,
            "message": self.message,
            "method": self.method,
            "start_xy": json_xy(self.start_xy),
            "order": self.order,
            "unreachable": self.unreachable,
            "stranded": self.stranded,
            "length_m": round(self.length_m, 3),
            "cost": round(self.cost, 3),
            "legs": [
                {
                    "goal": goal,
                    "goal_xy": json_xy(leg.goal_xy),
                    "from_xy": json_xy(leg.start_snapped_xy),
                    "stop_xy": json_xy(leg.goal_snapped_xy),
                    "goal_snap_m": round(leg.goal_snap_m, 3),
                    "length_m": round(leg.length_m, 3),
                    "cost": round(leg.graph_cost, 3),
                }
                for goal, leg in zip(self.order, self.legs, strict=True)
            ],
        }


def route_cost(cost: np.ndarray, order: list[int]) -> float:
    """Cost of visiting the nodes one after another, from a table of the costs between them."""
    return float(sum(cost[a, b] for a, b in pairwise(order)))


def held_karp_order(cost: np.ndarray) -> list[int]:
    """The cheapest order to visit the nodes ``1 .. n`` once each, starting at node 0 and not returning.

    ``best[visited][j]`` is the cheapest way to visit the set ``visited`` (bit ``j - 1`` stands for node ``j``) and
    end at ``j``. If no order through all nodes has a finite cost, the order visits the largest set that has one.
    """
    n = len(cost) - 1
    if n == 0:
        return []
    nodes = range(1, n + 1)
    c = cost.tolist()
    best = [[math.inf] * (n + 1) for _ in range(1 << n)]
    previous = [[0] * (n + 1) for _ in range(1 << n)]
    for j in nodes:
        best[1 << (j - 1)][j] = c[0][j]
    # adding a node makes the number of a set larger, so counting up meets every set after those it grows from
    for visited in range(1, 1 << n):
        for i in nodes:
            so_far = best[visited][i]
            if math.isinf(so_far):
                continue
            for j in nodes:
                grown = visited | (1 << (j - 1))
                if grown != visited and so_far + c[i][j] < best[grown][j]:
                    best[grown][j] = so_far + c[i][j]
                    previous[grown][j] = i

    visited = (1 << n) - 1
    last = min(nodes, key=lambda j: best[visited][j])
    if math.isinf(best[visited][last]):  # then the largest set, and of its routes the cheapest
        routes = [(s.bit_count(), -best[s][j], s, j) for s in range(1, 1 << n) for j in nodes if best[s][j] < math.inf]
        _, _, visited, last = max(routes)
    order = []
    while last != 0:
        order.append(last)
        visited, last = visited & ~(1 << (last - 1)), previous[visited][last]
    return order[::-1]


def nearest_neighbour_order(cost: np.ndarray) -> list[int]:
    """From node 0 always on to the cheapest node left. Ends early where none of them can be reached."""
    left = list(range(1, len(cost)))
    order = []
    here = 0
    while left:
        nearest = min(left, key=lambda j: cost[here, j])
        if math.isinf(cost[here, nearest]):
            break
        here = nearest
        left.remove(here)
        order.append(here)
    return order


def two_opt(cost: np.ndarray, order: list[int]) -> list[int]:
    """Reverse stretches of a visiting order (from node 0) for as long as that makes it cheaper."""
    route = [0, *order]
    best = route_cost(cost, route)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 1):
            for j in range(i + 1, len(route)):
                candidate = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                candidate_cost = route_cost(cost, candidate)
                if candidate_cost < best - 1e-9:  # more than rounding, or the loop might never end
                    route, best, improved = candidate, candidate_cost, True
    return route[1:]


def plan_tour(
    tmap: TraversabilityMap,
    start_xy: ArrayLike,
    goals_xy: ArrayLike,
    *,
    max_goal_snap_m: float = 2.5,
    spacing: float = SPACING_M,
) -> TourResult:
    """Plan a route from ``start_xy`` past all goals ``(N, 2)`` that it can reach, without coming back.

    The robot stops at the free cell nearest each goal, at most ``max_goal_snap_m`` from it. ``spacing`` is the
    distance between the points of the paths.
    """
    start_xy = np.asarray(start_xy, dtype=float)
    goals_xy = np.asarray(goals_xy, dtype=float).reshape(-1, 2)
    tour = TourResult(success=False, message="no goals", start_xy=start_xy, goals_xy=goals_xy)
    if len(goals_xy) == 0:
        return tour

    direct = [plan_path(tmap, start_xy, goal, max_goal_snap_m=max_goal_snap_m, smooth=False) for goal in goals_xy]
    reachable = [i for i, plan in enumerate(direct) if plan.success]
    tour.unreachable = [i for i, plan in enumerate(direct) if not plan.success]
    if not reachable:
        tour.message = direct[0].message if direct[0].start_failed else "no goal is reachable from the start"
        return tour

    stops = [direct[i].goal_snapped_xy for i in reachable]
    cost = _cost_table(tmap, [direct[i].graph_cost for i in reachable], stops)
    if len(stops) <= HELD_KARP_MAX_GOALS:
        tour.method = "held_karp"
        nodes = held_karp_order(cost)
    else:
        tour.method = "nearest_neighbour_2opt"
        nodes = two_opt(cost, nearest_neighbour_order(cost))
    tour.order = [reachable[node - 1] for node in nodes]
    tour.stranded = [goal for goal in reachable if goal not in tour.order]

    here = start_xy
    for node, goal in zip(nodes, tour.order, strict=True):
        # to the stop, not to the goal: with a climb limit the goal might snap to another cell from here, one that the
        # next leg cannot leave
        leg = _plan_to_stop(tmap, here, stops[node - 1], spacing=spacing)
        leg.goal_xy = goals_xy[goal].copy()
        leg.goal_snap_m = float(np.linalg.norm(leg.goal_snapped_xy - leg.goal_xy))
        tour.legs.append(leg)
        here = leg.goal_snapped_xy
    tour.success = True
    tour.message = (
        f"tour past {len(tour.order)} of {len(goals_xy)} goals ({tour.method}): {tour.length_m:.1f} m, "
        f"cost {tour.cost:.1f}"
    )
    if tour.unreachable:
        tour.message += f"; {len(tour.unreachable)} unreachable"
    if tour.stranded:
        tour.message += f"; {len(tour.stranded)} stranded (no way back out after one of them)"
    return tour


def _plan_to_stop(tmap: TraversabilityMap, start_xy: np.ndarray, stop_xy: np.ndarray, **options) -> PlanResult:
    """Plan to the centre of a cell and end exactly there."""
    return plan_path(tmap, start_xy, stop_xy, max_goal_snap_m=0.5 * tmap.grid.resolution, **options)


def _cost_table(tmap: TraversabilityMap, from_start: list[float], stops: list[np.ndarray]) -> np.ndarray:
    """A* costs from node to node: node 0 is the start (nothing leads back to it), node ``k + 1`` is ``stops[k]``."""

    def between(a: int, b: int) -> float:
        return _plan_to_stop(tmap, stops[a], stops[b], smooth=False).graph_cost  # inf without a route

    n = len(stops)
    cost = np.zeros((n + 1, n + 1))
    cost[0, 1:] = from_start
    for a in range(n):
        for b in range(a + 1, n):
            cost[a + 1, b + 1] = between(a, b)
            # the way back costs the same, unless the robot can go down where it cannot come up
            cost[b + 1, a + 1] = between(b, a) if tmap.climb_limited else cost[a + 1, b + 1]
    return cost
