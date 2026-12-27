"""The cheapest route between two points of the cost map (A* on its cells), shortened and smoothed for walking."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra

from drone_lab.paths import polyline_length

from .polyline import SPACING_M, evenly_spaced, path_cost, smooth_path
from .traversability import TraversabilityMap

if TYPE_CHECKING:
    from .approach import Approach

SQRT2 = math.sqrt(2.0)

# The moves from a cell to its neighbours as (dx, dy), and which of the four direction_costs a move pays. A move must
# be allowed in every cell it touches: the two it connects and, for a diagonal, the two it squeezes between.
MOVES = ((1, 0, 0), (-1, 0, 0), (0, 1, 1), (0, -1, 1), (1, 1, 2), (-1, 1, 3), (1, -1, 3), (-1, -1, 2))


@dataclass
class PlanResult:
    """A planned route, or why there is none."""

    success: bool
    message: str
    start_xy: np.ndarray  # as asked for
    goal_xy: np.ndarray
    start_snapped_xy: np.ndarray | None = None  # the free cell the route starts from
    goal_snapped_xy: np.ndarray | None = None  # where the robot stops
    start_snap_m: float = 0.0  # distance between the two starts, and between the two goals
    goal_snap_m: float = 0.0
    cells: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))  # A* path as (iy, ix)
    raw_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # the same path in metres
    shortcut_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # after the shortcuts
    path_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # smoothed: what the robot follows
    path_z: np.ndarray = field(default_factory=lambda: np.zeros(0))  # height of the ground along path_xy
    graph_cost: float = math.inf  # of the A* path (1 = a metre of flat open ground)
    path_cost: float = math.inf  # of path_xy
    expanded: int = 0  # cells A* visited
    failure: str = ""  # start_outside, start_blocked, goal_outside or unreachable
    approach: Approach | None = None  # the stop beside a person, if the route ends in one (plan_approach)

    @property
    def start_failed(self) -> bool:
        """The start is the problem, so no other goal would work either."""
        return self.failure in ("start_outside", "start_blocked")

    @property
    def length_m(self) -> float:
        return polyline_length(self.path_xy)

    @property
    def raw_length_m(self) -> float:
        return polyline_length(self.raw_xy)

    def to_dict(self) -> dict:
        """JSON summary, without the path."""
        return {
            "success": self.success,
            "message": self.message,
            "failure": self.failure,
            "start_xy": json_xy(self.start_xy),
            "goal_xy": json_xy(self.goal_xy),
            "start_snapped_xy": json_xy(self.start_snapped_xy),
            "goal_snapped_xy": json_xy(self.goal_snapped_xy),
            "start_snap_m": round(self.start_snap_m, 3),
            "goal_snap_m": round(self.goal_snap_m, 3),
            "length_m": round(self.length_m, 3),
            "raw_length_m": round(self.raw_length_m, 3),
            "graph_cost": round(self.graph_cost, 3) if math.isfinite(self.graph_cost) else None,
            "path_cost": round(self.path_cost, 3) if math.isfinite(self.path_cost) else None,
            "num_points": len(self.path_xy),
            "expanded": self.expanded,
            "approach": None if self.approach is None else self.approach.to_dict(),
        }


def json_xy(xy: np.ndarray | None) -> list[float] | None:
    return None if xy is None else [round(float(v), 4) for v in xy]


def direction_costs(tmap: TraversabilityMap) -> np.ndarray | None:
    """Cross-slope cost per metre ``(4, ny, nx)`` along x, y and the diagonals (1, 1) and (1, -1), None without any."""
    if tmap.cfg.w_cross_slope <= 0.0:
        return None
    s = math.sqrt(0.5)
    return np.stack([tmap.cross_slope_cost(ux, uy) for ux, uy in ((1.0, 0.0), (0.0, 1.0), (s, s), (s, -s))])


def no_climb_masks(tmap: TraversabilityMap) -> np.ndarray | None:
    """Per move of :data:`MOVES` the cells that rise too steeply for it ``(8, ny, nx)``, None without a climb limit."""
    if not tmap.climb_limited:
        return None
    return np.stack([tmap.no_climb(dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)) for dx, dy, _ in MOVES])


def astar(
    cost: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    resolution: float = 1.0,
    direction_cost: np.ndarray | None = None,
    no_climb: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Cheapest path between two cells ``(iy, ix)`` over ``cost`` per metre (``inf`` = no-go).

    A move costs its length times the mean cost of its two cells, :func:`direction_costs` included, and must not
    touch a cell that :func:`no_climb_masks` closes for it. Returns the cells ``(K, 2)`` of the path, its cost and the
    number of cells visited. Without a path: no cells and ``inf``.
    """
    ny, nx = cost.shape
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    for (iy, ix), name in ((start, "start"), (goal, "goal")):
        if not (0 <= iy < ny and 0 <= ix < nx):
            raise ValueError(f"{name} cell {(iy, ix)} is outside the {ny}x{nx} grid")
    if direction_cost is not None and direction_cost.shape != (4, ny, nx):
        raise ValueError(f"direction_cost must have shape (4, {ny}, {nx}), not {direction_cost.shape}")
    if no_climb is not None and no_climb.shape != (8, ny, nx):
        raise ValueError(f"no_climb must have shape (8, {ny}, {nx}), not {no_climb.shape}")
    no_cells = np.zeros((0, 2), dtype=int)
    if not (np.isfinite(cost[start]) and np.isfinite(cost[goal])):
        return no_cells, math.inf, 0

    # flat lists with a ring of no-go cells around the grid: fast in a Python loop, and no move can leave the grid
    width = nx + 2

    def flat(layer: np.ndarray, edge: float) -> list:
        return np.pad(layer, 1, constant_values=edge).ravel().tolist()

    cost_at = flat(cost, math.inf)
    extra_at = [[0.0] * len(cost_at)] * 4 if direction_cost is None else [flat(layer, 0.0) for layer in direction_cost]
    closed_at = [[False] * len(cost_at)] * 8 if no_climb is None else [flat(layer, False) for layer in no_climb]
    moves = []
    for (dx, dy, axis), closed in zip(MOVES, closed_at, strict=True):
        diagonal = dx != 0 and dy != 0
        side_x, side_y = (dx, dy * width) if diagonal else (0, 0)  # to the cells a diagonal squeezes between
        half_length = 0.5 * (SQRT2 if diagonal else 1.0) * resolution
        moves.append((dx + dy * width, side_x, side_y, half_length, extra_at[axis], closed))

    source = (start[0] + 1) * width + start[1] + 1
    target = (goal[0] + 1) * width + goal[1] + 1
    goal_row, goal_col = divmod(target, width)
    cheapest = float(cost[np.isfinite(cost)].min()) * resolution

    def to_go(cell: int) -> float:
        """Least possible cost to the goal: straight and diagonal moves over the cheapest ground."""
        row, col = divmod(cell, width)
        dx, dy = abs(col - goal_col), abs(row - goal_row)
        return cheapest * (dx + dy + (SQRT2 - 2.0) * min(dx, dy))

    previous, total, expanded = _search(cost_at, moves, source, target, to_go)
    if math.isinf(total):
        return no_cells, math.inf, expanded
    path = [target]
    while path[-1] != source:
        path.append(previous[path[-1]])
    rows, cols = np.divmod(path[::-1], width)
    return np.column_stack([rows - 1, cols - 1]), total, expanded


def _search(
    cost_at: list[float], moves: list[tuple], source: int, target: int, to_go: Callable[[int], float]
) -> tuple[dict[int, int], float, int]:
    """The loop of :func:`astar`: the cell before each cell, the cost to the target and the number of cells visited."""
    free = [math.isfinite(c) for c in cost_at]
    best = [math.inf] * len(cost_at)
    best[source] = 0.0
    previous = {}
    done = bytearray(len(cost_at))
    queue = [(to_go(source), 0.0, source)]
    expanded = 0
    while queue:
        _, so_far, u = heapq.heappop(queue)
        if done[u]:
            continue
        done[u] = 1
        expanded += 1
        if u == target:
            return previous, so_far, expanded
        for offset, side_x, side_y, half_length, extra, closed in moves:
            v, a, b = u + offset, u + side_x, u + side_y
            if done[v] or not (free[v] and free[a] and free[b]):
                continue
            if closed[u] or closed[v] or closed[a] or closed[b]:
                continue
            total = so_far + half_length * (cost_at[u] + cost_at[v] + extra[u] + extra[v])
            if total < best[v]:
                best[v] = total
                previous[v] = u
                heapq.heappush(queue, (total + to_go(v), total, v))
    return previous, math.inf, expanded


def _move_graph(
    cost: np.ndarray, resolution: float, direction_cost: np.ndarray | None, no_climb: np.ndarray | None
) -> csr_matrix:
    """The moves of :func:`astar` as a sparse matrix over the flat cells, to look at all goals at once."""
    ny, nx = cost.shape
    free = np.isfinite(cost)
    index = np.arange(ny * nx).reshape(ny, nx)
    sources, targets, weights = [], [], []
    for m, (dx, dy, axis) in enumerate(MOVES):
        # the grid without the row or column the move would leave it from, and the same cells moved
        u = np.s_[max(0, -dy) : ny - max(0, dy), max(0, -dx) : nx - max(0, dx)]
        v = np.s_[max(0, dy) : ny + min(0, dy), max(0, dx) : nx + min(0, dx)]
        diagonal = dx != 0 and dy != 0
        touched = [u, v, (u[0], v[1]), (v[0], u[1])] if diagonal else [u, v]
        allowed = np.logical_and.reduce([free[cells] for cells in touched])
        if no_climb is not None:
            allowed &= ~np.logical_or.reduce([no_climb[m][cells] for cells in touched])
        weight = cost[u] + cost[v]
        if direction_cost is not None:
            weight = weight + direction_cost[axis][u] + direction_cost[axis][v]
        half_length = 0.5 * resolution * (SQRT2 if diagonal else 1.0)
        sources.append(index[u][allowed])
        targets.append(index[v][allowed])
        weights.append(half_length * weight[allowed])
    edges = (np.concatenate(sources), np.concatenate(targets))
    return csr_matrix((np.concatenate(weights), edges), shape=(ny * nx, ny * nx))


def cost_to_come(tmap: TraversabilityMap, start_cell: tuple[int, int]) -> np.ndarray:
    """What :func:`astar` would find as the cost from ``start_cell`` to every cell ``(ny, nx)``, ``inf`` if no path."""
    ny, nx = tmap.cost.shape
    iy, ix = start_cell
    if not (0 <= iy < ny and 0 <= ix < nx):
        raise ValueError(f"start cell {(iy, ix)} is outside the {ny}x{nx} grid")
    if not np.isfinite(tmap.cost[iy, ix]):
        return np.full((ny, nx), np.inf)
    graph = _move_graph(tmap.cost, tmap.grid.resolution, direction_costs(tmap), no_climb_masks(tmap))
    return dijkstra(graph, indices=int(iy * nx + ix)).reshape(ny, nx)


def reachable_mask(cost: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Cells the moves can reach without a climb limit: the free cells connected to ``start`` by their sides.

    Diagonal moves add none, as the two cells beside them must be free too.
    """
    labels, _ = ndimage.label(np.isfinite(cost))
    return (labels == labels[start]) & (labels > 0)


def reachable_cells(cost: np.ndarray, start: tuple[int, int], no_climb: np.ndarray | None = None) -> np.ndarray:
    """Cells :func:`astar` can reach from ``start``. With a climb limit there may be no way back from some of them."""
    if no_climb is None or not np.isfinite(cost[start]):
        return reachable_mask(cost, start)
    graph = _move_graph(cost, 1.0, None, no_climb)
    reached = breadth_first_order(graph, int(start[0] * cost.shape[1] + start[1]), return_predecessors=False)
    mask = np.zeros(cost.shape, dtype=bool)
    mask.flat[reached] = True
    return mask


def snap_to_free(allowed: np.ndarray, cell: tuple[int, int]) -> tuple[tuple[int, int] | None, float]:
    """The allowed cell nearest to ``cell`` and its distance in cells, ``(None, inf)`` without any."""
    if not allowed.any():
        return None, math.inf
    iy, ix = cell
    _, (nearest_y, nearest_x) = ndimage.distance_transform_edt(~allowed, return_indices=True)
    y, x = int(nearest_y[iy, ix]), int(nearest_x[iy, ix])
    return (y, x), math.hypot(y - iy, x - ix)


def _snap_ends(
    tmap: TraversabilityMap,
    res: PlanResult,
    no_climb: np.ndarray | None,
    max_start_snap_m: float,
    max_goal_snap_m: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Move both ends of a plan to free cells and return these. Without them: None, and ``res`` says why."""
    start_y, start_x, start_inside = tmap.world_to_cell(*res.start_xy)
    goal_y, goal_x, goal_inside = tmap.world_to_cell(*res.goal_xy)
    if not start_inside:
        res.failure = "start_outside"
        res.message = f"start {res.start_xy.tolist()} is outside the map {tmap.grid.extent}"
        return None
    if not goal_inside:
        res.failure = "goal_outside"
        res.message = f"goal {res.goal_xy.tolist()} is outside the map {tmap.grid.extent}"
        return None

    start_cell, moved_cells = snap_to_free(np.isfinite(tmap.cost), (start_y, start_x))
    moved_m = moved_cells * tmap.grid.resolution
    if moved_m > max_start_snap_m:
        res.failure = "start_blocked"
        res.message = f"no free cell within {max_start_snap_m} m of the start (nearest {moved_m:.2f} m)"
        return None
    goal_cell, _ = snap_to_free(reachable_cells(tmap.cost, start_cell, no_climb), (goal_y, goal_x))
    res.start_snapped_xy = np.array(tmap.cell_to_world(*start_cell))
    res.start_snap_m = float(np.linalg.norm(res.start_snapped_xy - res.start_xy))
    res.goal_snapped_xy = np.array(tmap.cell_to_world(*goal_cell))
    res.goal_snap_m = float(np.linalg.norm(res.goal_snapped_xy - res.goal_xy))
    if res.goal_snap_m > max_goal_snap_m:
        res.failure = "unreachable"
        res.message = (
            f"the goal is not reachable: the closest reachable cell is {res.goal_snap_m:.2f} m away "
            f"(limit {max_goal_snap_m} m)"
        )
        return None
    return start_cell, goal_cell


def plan_path(
    tmap: TraversabilityMap,
    start_xy: ArrayLike,
    goal_xy: ArrayLike,
    *,
    max_start_snap_m: float = 2.0,
    max_goal_snap_m: float = 6.0,
    smooth: bool = True,
    spacing: float = SPACING_M,
) -> PlanResult:
    """Plan from ``start_xy`` to ``goal_xy`` [m, world], with points every ``spacing`` metres.

    Both ends move to the nearest free cell if they have to, the goal to one the start can reach. A person stands on
    no-go cells, so a route to them ends beside them.
    """
    start_xy, goal_xy = np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float)
    res = PlanResult(success=False, message="", start_xy=start_xy, goal_xy=goal_xy)
    no_climb = no_climb_masks(tmap)
    ends = _snap_ends(tmap, res, no_climb, max_start_snap_m, max_goal_snap_m)
    if ends is None:
        return res
    res.cells, res.graph_cost, res.expanded = astar(
        tmap.cost, *ends, resolution=tmap.grid.resolution, direction_cost=direction_costs(tmap), no_climb=no_climb
    )
    res.raw_xy = np.column_stack(tmap.cell_to_world(*res.cells.T))
    if smooth:
        res.shortcut_xy, res.path_xy = smooth_path(tmap, res.raw_xy, spacing)
    else:
        res.shortcut_xy, res.path_xy = res.raw_xy, evenly_spaced(res.raw_xy, spacing)
    res.path_cost = path_cost(tmap, res.path_xy)
    res.path_z = tmap.height_at(res.path_xy)
    res.success = True
    res.message = (
        f"path {res.length_m:.1f} m (A* {res.raw_length_m:.1f} m, {res.expanded} nodes expanded); "
        f"goal moved {res.goal_snap_m:.2f} m to a reachable free cell"
    )
    return res
