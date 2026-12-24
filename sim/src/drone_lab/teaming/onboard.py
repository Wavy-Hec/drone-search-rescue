"""What the walking robots sense for themselves: a map of what they see, new routes on it, and a pose estimate.

This is the ``--replan`` and ``--localize`` part of ``scripts/rescue_finale.py``. It works on plain arrays, so the
tests run it without a simulator. Every robot has its own map and estimate: the robots of one walk are independent
trials.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from drone_lab.mapping import GridSpec

from .localization import DriftingOdometry, LocalizerCfg, MapLocalizer, OdometryDriftCfg, wrap_angle
from .online_map import RobotMap, RobotMapCfg
from .replan import PlanFn, ReplanCfg, Replanner
from .traversability import (
    Footprint,
    IncrementalTraversability,
    TraversabilityCfg,
    TraversabilityMap,
    fill_small_holes,
)

LOCALIZE_MODES = ("odometry", "map")


@dataclass(frozen=True)
class OnboardCfg:
    """What the robots sense for themselves; by default nothing."""

    replan: bool = False  # map with the robot's own sensor, and plan again when the route ahead is blocked
    # Steer by "odometry" alone, by odometry matched against the drone's "map", or by the true pose (None).
    localize: str | None = None
    match_objects: bool = True  # with "map": also match the range sensor's hits to the drone's obstacle cells
    map_period_s: float = 0.2  # between map updates
    scan_period_s: float = 0.4  # between matches
    map: RobotMapCfg = field(default_factory=RobotMapCfg)
    replanning: ReplanCfg = field(default_factory=ReplanCfg)
    drift: OdometryDriftCfg = field(default_factory=OdometryDriftCfg)
    localizer: LocalizerCfg = field(default_factory=LocalizerCfg)
    seed: int = 0  # of the odometry drift

    def __post_init__(self):
        if self.localize is not None and self.localize not in LOCALIZE_MODES:
            raise ValueError(f"localize must be None or one of {LOCALIZE_MODES}, not {self.localize!r}")


@dataclass
class RobotSensing:
    """One robot's part of :class:`OnboardSensing`; what is switched off is None."""

    map: RobotMap | None = None
    traversability: IncrementalTraversability | None = None
    replanner: Replanner | None = None
    odometry: DriftingOdometry | None = None
    localizer: MapLocalizer | None = None
    routes: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (time [s], new route)
    # (time [s], position error [m], heading error [rad]) of every policy step
    errors: list[tuple[float, float, float]] = field(default_factory=list)
    # matches by outcome: "applied" or why the odometry was kept
    matches: Counter = field(default_factory=Counter)
    object_matches: Counter = field(default_factory=Counter)
    restarts: int = 0  # of the estimate at the true pose: the first step and every respawn


def _to_frame(points_xy: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """World points ``(N, 2)`` in the yaw-aligned frame of a robot at ``xy``."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = points_xy - xy
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def _to_world(points_xy: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """The inverse of :func:`_to_frame`."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack(
        [xy[0] + c * points_xy[:, 0] - s * points_xy[:, 1], xy[1] + s * points_xy[:, 0] + c * points_xy[:, 1]]
    )


def _without_misses(hits: np.ndarray) -> np.ndarray:
    hits = np.asarray(hits, dtype=float)
    return hits[np.all(np.isfinite(hits), axis=1)]


class OnboardSensing:
    """The robots' own sensing in one walk.

    Every policy step, :meth:`follower_pose` gives the poses the path followers steer by. When one of the ``due_*``
    methods asks for sensor data, :meth:`observe` takes it in and returns new routes.

    ``grid``, ``elevation``, ``traversability_cfg``, ``footprints`` and ``obstacles`` are what the first route
    ``route_xy`` was planned with; the route ends in a straight leg of ``final_leg_m``. New routes are planned with
    ``plan_fn(tmap, start_xy)``, or with A* to ``goal_xy``.
    """

    def __init__(
        self,
        cfg: OnboardCfg,
        *,
        grid: GridSpec,
        elevation: np.ndarray,
        traversability_cfg: TraversabilityCfg,
        footprints: list[Footprint],
        obstacles: np.ndarray | None,
        route_xy: ArrayLike,
        goal_xy: ArrayLike,
        num_robots: int,
        step_dt: float,
        final_leg_m: float = 0.0,
        plan_fn: PlanFn | None = None,
    ):
        self.cfg = cfg
        self.step_dt = step_dt
        self.map_every = max(1, round(cfg.map_period_s / step_dt))  # policy steps between map updates
        self.scan_every = max(1, round(cfg.scan_period_s / step_dt))  # and between matches
        self.steps = 0
        self.robots = [RobotSensing() for _ in range(num_robots)]
        self.open_cells: np.ndarray | None = None  # cells the drone's map gave no reason to avoid
        self.matching_objects = cfg.localize == "map" and cfg.match_objects and obstacles is not None
        if cfg.replan:
            first = IncrementalTraversability(elevation, grid, traversability_cfg, footprints, obstacles)
            m = first.map
            self.open_cells = ~(m.lethal_terrain | m.lethal_objects | m.lethal_obstacles)
            for robot in self.robots:
                robot.traversability = copy.deepcopy(first)
                robot.map = RobotMap(grid, elevation, obstacles, cfg.map)
                robot.replanner = Replanner(
                    robot.traversability.map, route_xy, goal_xy, cfg.replanning, plan_fn, final_leg_m
                )
        if self.localizing:
            # matched against the elevation the planner uses, with small holes filled
            filled, _ = fill_small_holes(
                elevation, traversability_cfg.fill_holes_iterations, traversability_cfg.fill_holes_min_neighbors
            )
            seeds = np.random.SeedSequence(cfg.seed).spawn(num_robots)
            for robot, seed in zip(self.robots, seeds, strict=True):
                robot.odometry = DriftingOdometry(cfg.drift, np.random.default_rng(seed))
                robot.localizer = MapLocalizer(
                    filled,
                    grid,
                    cfg.localizer,
                    cfg.drift,
                    use_map=cfg.localize == "map",
                    obstacles=obstacles if self.matching_objects else None,
                )

    @property
    def localizing(self) -> bool:
        """The followers steer by an estimate."""
        return self.cfg.localize is not None

    def due_map(self, step: int) -> bool:
        """Whether :meth:`observe` wants the ``map_hits`` of this policy step (0-based)."""
        return self.cfg.replan and step % self.map_every == 0

    def due_scan(self, step: int) -> bool:
        """The same for the ``height_scan``."""
        return self.cfg.localize == "map" and step % self.scan_every == 0

    def due_objects(self, step: int) -> bool:
        """The same for the ``object_hits``."""
        return self.matching_objects and self.due_scan(step)

    def traversability(self, robot: int) -> TraversabilityMap | None:
        """The cost map the robot plans on now; None without re-planning."""
        r = self.robots[robot]
        return None if r.traversability is None else r.traversability.map

    def follower_pose(
        self, xy: np.ndarray, yaw: np.ndarray, restart: np.ndarray, velocity_xy: np.ndarray, yaw_rate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The poses ``(xy (N, 2), yaw (N,))`` the path followers steer by: the true ones, or the estimates.

        All arguments are the truth in the world frame. ``restart`` marks the robots put down at a new pose since the
        last call (the first step, a respawn); their estimate starts again there.
        """
        self.steps += 1
        if not self.localizing:
            return xy, yaw
        t = self.steps * self.step_dt
        xy = np.asarray(xy, dtype=float)
        yaw = np.asarray(yaw, dtype=float)
        out_xy, out_yaw = xy.copy(), yaw.copy()
        for i, r in enumerate(self.robots):
            if restart[i]:
                r.localizer.reset((xy[i, 0], xy[i, 1], yaw[i]))
                r.restarts += 1
            else:
                velocity = np.asarray(velocity_xy[i], dtype=float)[None]
                vx, vy = _to_frame(velocity, np.zeros(2), float(yaw[i]))[0]
                r.localizer.predict(*r.odometry.measure(float(vx), float(vy), float(yaw_rate[i])), self.step_dt)
            estimate = r.localizer.pose
            out_xy[i], out_yaw[i] = estimate[:2], estimate[2]
            error_m = float(np.hypot(*(estimate[:2] - xy[i])))
            r.errors.append((t, error_m, float(abs(wrap_angle(estimate[2] - yaw[i])))))
        return out_xy, out_yaw

    def observe(
        self,
        t: float,
        xy: np.ndarray,
        yaw: np.ndarray,
        *,
        progress: np.ndarray,
        active: np.ndarray,
        map_hits: np.ndarray | None = None,
        height_scan: np.ndarray | None = None,
        object_hits: np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        """Take in what the robots sensed at time ``t`` [s]; returns ``{robot: new route (M, 2)}`` for those that
        planned again. The straight leg a new route ends in is ``robots[i].replanner.final_leg_m``.

        ``xy`` and ``yaw`` are the true poses, ``progress`` is how far each follower is along its route [m], and
        robots that are not ``active`` are left alone. The hits are ``(N, rays, 3)`` in the world, misses non-finite:
        ``map_hits`` and ``object_hits`` from the range sensor, ``height_scan`` from the height scanner.
        """
        routes = {}
        xy = np.asarray(xy, dtype=float)
        yaw = np.asarray(yaw, dtype=float)
        for i, r in enumerate(self.robots):
            if not active[i]:
                continue
            pose = xy[i], float(yaw[i])
            # the matches first, so the map gets its hits where the corrected estimate puts them
            if height_scan is not None and self.cfg.localize == "map":
                scan = _without_misses(height_scan[i])
                r.localizer.add_scan(_to_frame(scan[:, :2], *pose), scan[:, 2])
                r.matches[r.localizer.correct().reason or "applied"] += 1
            if object_hits is not None and self.matching_objects:
                hits = _without_misses(object_hits[i])
                result = r.localizer.correct_objects(_to_frame(hits[:, :2], *pose), hits[:, 2])
                r.object_matches[result.reason or "applied"] += 1
            if map_hits is not None and self.cfg.replan:
                route = self._map_and_replan(r, t, *pose, float(progress[i]), _without_misses(map_hits[i]))
                if route is not None:
                    routes[i] = route
        return routes

    def _map_and_replan(
        self, r: RobotSensing, t: float, xy: np.ndarray, yaw: float, progress_m: float, hits: np.ndarray
    ) -> np.ndarray | None:
        """Add the hits to the robot's map and check its route on it; returns the new route, if it needs one."""
        if r.localizer is not None:
            # the hits go where the robot thinks they are
            in_frame = _to_frame(hits[:, :2], xy, yaw)
            xy, yaw = r.localizer.pose[:2], float(r.localizer.pose[2])
            hits = np.column_stack([_to_world(in_frame, xy, yaw), hits[:, 2]])
        r.map.add_hits(hits, xy)
        r.traversability.update(r.map.elevation(), r.map.obstacles(), tolerance_m=self.cfg.map.elevation_tolerance_m)
        plan = r.replanner.step(xy, progress_m, float(t))
        if plan is None:
            return None
        r.routes.append((float(t), plan.path_xy.copy()))
        return plan.path_xy

    def robot_summary(self, robot: int, until_t: float | None = None) -> dict:
        """What one robot sensed, for the walk's summary; the errors of its estimate count up to ``until_t`` [s]."""
        r = self.robots[robot]
        out: dict = {}
        if r.replanner is not None:
            steps = np.diff(r.replanner.route_xy, axis=0)
            out["replans"] = r.replanner.replans
            out["replan_attempts"] = len(r.replanner.events)
            out["replan_events"] = [e.to_dict() for e in r.replanner.events]
            out["final_route_length_m"] = round(float(np.sum(np.linalg.norm(steps, axis=1))), 2)
            out["mapped_obstacle_cells"] = int(r.map.found_cells(self.open_cells).sum())
            out["cleared_obstacle_cells"] = int(r.map.cleared_cells().sum())
            out["map_cells_seen"] = int(r.map.seen.sum())
        if r.localizer is not None:
            out["localization"] = self._localization_summary(r, until_t)
        return out

    def _localization_summary(self, r: RobotSensing, until_t: float | None) -> dict:
        out = {"mode": self.cfg.localize, "restarts": r.restarts, "matches": dict(r.matches)}
        if self.matching_objects:
            out["object_matches"] = dict(r.object_matches)
        errors = np.array([e for e in r.errors if until_t is None or e[0] <= until_t + 1e-9])
        if len(errors):
            position, heading = errors[:, 1], np.degrees(errors[:, 2])
            out["error_mean_m"] = round(float(position.mean()), 3)
            out["error_p95_m"] = round(float(np.percentile(position, 95)), 3)
            out["error_max_m"] = round(float(position.max()), 3)
            out["error_final_m"] = round(float(position[-1]), 3)
            out["heading_error_mean_deg"] = round(float(heading.mean()), 2)
            out["heading_error_max_deg"] = round(float(heading.max()), 2)
        return out

    def summary(self, until_t: list[float | None] | None = None) -> dict:
        """Settings and totals over the robots; ``until_t`` per robot, see :meth:`robot_summary`."""
        if until_t is None:
            until_t = [None] * len(self.robots)
        per = [self.robot_summary(i, until) for i, until in enumerate(until_t)]
        out: dict = {"replan": self.cfg.replan, "localize": self.cfg.localize, "settings": asdict(self.cfg)}
        if self.cfg.replan:
            out["replans_total"] = sum(p["replans"] for p in per)
            out["robots_replanned"] = sum(p["replans"] > 0 for p in per)
            out["mapped_obstacle_cells_mean"] = round(float(np.mean([p["mapped_obstacle_cells"] for p in per])), 1)
        if self.localizing:
            loc = [p["localization"] for p in per]
            if all("error_mean_m" in p for p in loc):
                out["localization_error_mean_m"] = round(float(np.mean([p["error_mean_m"] for p in loc])), 3)
                out["localization_error_final_mean_m"] = round(float(np.mean([p["error_final_m"] for p in loc])), 3)
                out["localization_error_max_m"] = round(max(p["error_max_m"] for p in loc), 3)
            out["matches"] = dict(sum((r.matches for r in self.robots), Counter()))
            if self.matching_objects:
                out["object_matches"] = dict(sum((r.object_matches for r in self.robots), Counter()))
        return out
