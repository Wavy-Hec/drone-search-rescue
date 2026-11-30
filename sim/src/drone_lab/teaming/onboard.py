"""The robots' own sensing during a walk: a map of what each robot sees, a watch on its route, a pose estimate.

Ties :mod:`.online_map`, :mod:`.replan` and :mod:`.localization` together for the rescue walk
(``scripts/rescue_finale.py --replan / --localize``), robot by robot, from plain arrays, so the same code runs in
the simulator and in the CPU tests:

* every policy step, :meth:`OnboardSensing.follower_pose` gives the pose each path follower steers by: the true
  pose, or with :attr:`OnboardCfg.localize` the estimate of a :class:`~.localization.MapLocalizer` (odometry with
  drift; ``map``: corrected by matching what the robot senses against the drone's map);
* every :attr:`OnboardCfg.scan_period_s` (``localize="map"``), :meth:`OnboardSensing.observe` adds each robot's
  height scan and matches it; given the drone's obstacle cells (a surface map), it also matches the range sensor's
  hits on what stands on the ground against them (:attr:`OnboardCfg.match_objects`);
* every :attr:`OnboardCfg.map_period_s` (:attr:`OnboardCfg.replan`), it fuses each robot's ray hits into its own
  map (:class:`~.online_map.RobotMap`), brings its cost map up to date
  (:class:`~.traversability.IncrementalTraversability`) and checks its route (:class:`~.replan.Replanner`); the
  new routes come back to be handed to the path follower, each with the straight leg it ends in
  (:attr:`~.replan.Replanner.final_leg_m`). A new route is planned as the caller asks (``plan_fn``, e.g. an
  approach to the person on the robot's own map), else with A* to the person.

With a pose estimate, the hits go into the map where the robot thinks they are: from the sensor's true pose (where
the rays really started) into the robot's frame, then into the world with the estimate. The object match takes the
hits into the robot's frame the same way and looks for the pose that puts them on the drone's obstacle cells; in a
step with both, it comes first, so the map gets the hits where the corrected estimate puts them. Every robot keeps
its own map and estimate: the robots of one walk are independent trials.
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

__all__ = ["LOCALIZE_MODES", "OnboardCfg", "OnboardSensing", "RobotSensing"]

LOCALIZE_MODES = ("odometry", "map")
"""Pose estimates: odometry alone, or odometry corrected by matching the height scan against the drone's map."""


@dataclass(frozen=True)
class OnboardCfg:
    """What the robots sense for themselves during a walk (both off: they steer by the true pose, on the plan)."""

    replan: bool = False
    """Map with the robot's own sensor and plan again when the route ahead is blocked."""
    localize: str | None = None
    """None: the true pose; ``odometry`` or ``map`` (:data:`LOCALIZE_MODES`): steer and map by the estimate."""
    match_objects: bool = True
    """With ``localize="map"`` and the drone's obstacle cells (a surface map): match the range sensor's hits on what
    stands on the ground against them too, with every height scan (False: the height scan alone)."""
    map_period_s: float = 0.2
    """How often the ray hits are fused and the route checked [s]."""
    scan_period_s: float = 0.4
    """How often a height scan is matched (and, with the object match, a scan of the range sensor) [s]."""
    map: RobotMapCfg = field(default_factory=RobotMapCfg)
    replanning: ReplanCfg = field(default_factory=ReplanCfg)
    drift: OdometryDriftCfg = field(default_factory=OdometryDriftCfg)
    localizer: LocalizerCfg = field(default_factory=LocalizerCfg)
    seed: int = 0
    """Seed of the odometry drift (each robot gets its own)."""

    def __post_init__(self):
        if self.localize is not None and self.localize not in LOCALIZE_MODES:
            raise ValueError(f"localize must be None or one of {LOCALIZE_MODES}, not {self.localize!r}")

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass
class RobotSensing:
    """One robot's part of :class:`OnboardSensing`."""

    map: RobotMap | None = None
    traversability: IncrementalTraversability | None = None
    replanner: Replanner | None = None
    odometry: DriftingOdometry | None = None
    localizer: MapLocalizer | None = None
    routes: list[tuple[float, np.ndarray]] = field(default_factory=list)
    """``(time [s], route)`` of every new route."""
    errors: list[tuple[float, float, float]] = field(default_factory=list)
    """``(time [s], position error [m], heading error [rad])`` of the estimate, every policy step."""
    matches: Counter = field(default_factory=Counter)
    """Height-scan matches by outcome: ``applied`` or why the odometry was kept."""
    object_matches: Counter = field(default_factory=Counter)
    """Object matches by outcome, the same way (with :attr:`OnboardSensing.matching_objects`)."""
    restarts: int = 0
    """Times the estimate was restarted at the true pose (the first step and every respawn)."""


def _to_frame(points_xy: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """World points ``(N, 2)`` in the yaw-aligned frame of a robot at ``xy`` with heading ``yaw``."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = points_xy - xy
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def _to_world(points_xy: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """Points ``(N, 2)`` of the yaw-aligned frame of a robot at ``xy`` with heading ``yaw``, in the world."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack(
        [xy[0] + c * points_xy[:, 0] - s * points_xy[:, 1], xy[1] + s * points_xy[:, 0] + c * points_xy[:, 1]]
    )


class OnboardSensing:
    """The robots' own sensing in one walk (see the module docstring)."""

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
        """
        Args:
            cfg: What to sense.
            grid, elevation, traversability_cfg, footprints, obstacles: The inputs the route was planned with: the
                drone's elevation after the apron fill [m], the robot's limits, the pins' footprints (the goal's
                included) and the surface map's obstacle cells (or None), which the object match uses too.
            route_xy: The planned route [m].
            goal_xy: The person the robots walk to [m].
            num_robots: Robots in the walk.
            step_dt: Policy step [s].
            final_leg_m: The straight leg the planned route ends in [m] (0: none): once on it, a robot plans no more.
            plan_fn: How a robot plans a new route on its own map, ``plan_fn(tmap, start_xy) -> PlanResult`` (the
                :class:`~.replan.Replanner`'s; e.g. :func:`~.approach.plan_approach` to the person's footprint, as
                the first plan was made). None: A* to ``goal_xy``.
        """
        self.cfg = cfg
        self.grid = grid
        self.step_dt = float(step_dt)
        self.map_every = max(1, round(cfg.map_period_s / self.step_dt))
        """Policy steps between two map updates."""
        self.scan_every = max(1, round(cfg.scan_period_s / self.step_dt))
        """Policy steps between two height-scan matches (and object matches)."""
        self.steps = 0
        """Calls of :meth:`follower_pose` so far (one per policy step)."""
        self.robots = [RobotSensing() for _ in range(int(num_robots))]
        self.open_cells: np.ndarray | None = None
        """Cells the drone's map gave no reason to avoid (no terrain limit, pin or surface obstacle)."""
        if cfg.replan:
            first = IncrementalTraversability(elevation, grid, traversability_cfg, footprints, obstacles)
            m = first.map
            self.open_cells = ~(m.lethal_terrain | m.lethal_objects | m.lethal_obstacles)
            for i, robot in enumerate(self.robots):
                robot.traversability = first if i == 0 else copy.deepcopy(first)
                robot.map = RobotMap(grid, elevation, obstacles, cfg.map)
                robot.replanner = Replanner(
                    robot.traversability.map, route_xy, goal_xy, cfg.replanning, plan_fn, final_leg_m
                )
        self.matching_objects = cfg.localize == "map" and cfg.match_objects and obstacles is not None
        """The localizers also match the range sensor's hits against the drone's obstacle cells (``localize="map"``
        with obstacle cells, unless :attr:`OnboardCfg.match_objects` is off)."""
        if cfg.localize is not None:
            # the map the scans are matched against: the planner's elevation (small holes filled)
            matched, _ = fill_small_holes(
                elevation, traversability_cfg.fill_holes_iterations, traversability_cfg.fill_holes_min_neighbors
            )
            seeds = np.random.SeedSequence(cfg.seed).spawn(len(self.robots))
            for robot, seed in zip(self.robots, seeds, strict=True):
                robot.odometry = DriftingOdometry(cfg.drift, np.random.default_rng(seed))
                robot.localizer = MapLocalizer(
                    matched,
                    grid,
                    cfg.localizer,
                    cfg.drift,
                    use_map=cfg.localize == "map",
                    obstacles=obstacles if self.matching_objects else None,
                )

    # --------------------------------------------------------------------------------------------- queries
    @property
    def localizing(self) -> bool:
        """The followers steer by an estimate."""
        return self.cfg.localize is not None

    def due_map(self, step: int) -> bool:
        """Whether the ray hits of policy step ``step`` (0-based) are wanted."""
        return self.cfg.replan and step % self.map_every == 0

    def due_scan(self, step: int) -> bool:
        """Whether the height scans of policy step ``step`` (0-based) are wanted."""
        return self.cfg.localize == "map" and step % self.scan_every == 0

    def due_objects(self, step: int) -> bool:
        """Whether the range sensor's hits of policy step ``step`` (0-based) are wanted for the object match: with
        every height scan, when :attr:`matching_objects`."""
        return self.matching_objects and self.due_scan(step)

    def traversability(self, robot: int) -> TraversabilityMap | None:
        """The cost map robot ``robot`` plans on now (None without :attr:`OnboardCfg.replan`)."""
        r = self.robots[robot]
        return None if r.traversability is None else r.traversability.map

    # --------------------------------------------------------------------------------------- every step
    def follower_pose(
        self,
        xy: np.ndarray,
        yaw: np.ndarray,
        restart: np.ndarray,
        velocity_xy: np.ndarray,
        yaw_rate: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The poses the path followers steer by this policy step.

        Args:
            xy: True positions ``(N, 2)`` [m].
            yaw: True headings ``(N,)`` [rad].
            restart: Robots put down at a new pose since the last call ``(N,)`` (the first step, a respawn): their
                estimate restarts at the true pose.
            velocity_xy: True horizontal velocities in the world frame ``(N, 2)`` [m/s].
            yaw_rate: True yaw rates ``(N,)`` [rad/s].

        Returns:
            ``(xy (N, 2), yaw (N,))``: the true pose, or the estimates when localizing.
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
                # the odometry measures the motion in the robot's yaw-aligned frame
                v = _to_frame(np.asarray(velocity_xy[i], dtype=float)[None, :2], np.zeros(2), float(yaw[i]))[0]
                r.localizer.predict(*r.odometry.measure(float(v[0]), float(v[1]), float(yaw_rate[i])), self.step_dt)
            est = r.localizer.pose
            out_xy[i], out_yaw[i] = est[:2], est[2]
            r.errors.append((t, float(np.hypot(*(est[:2] - xy[i]))), float(abs(wrap_angle(est[2] - yaw[i])))))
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
        """Take in what the robots sensed at time ``t`` and say which ones get a new route.

        Args:
            t: Time [s].
            xy: True positions ``(N, 2)`` [m].
            yaw: True headings ``(N,)`` [rad].
            progress: Each follower's progress along its current route ``(N,)`` [m].
            active: Robots still walking ``(N,)``; the others are left alone.
            map_hits: The mapping sensor's hits ``(N, R, 3)`` [m, world frame; misses non-finite], or None.
            height_scan: The height scanner's hits ``(N, K, 3)`` [m, world frame], or None.
            object_hits: The same sensor's hits for the object match (:meth:`due_objects`), or None.

        Returns:
            ``{robot: new route (M, 2)}`` for the robots that planned again; the straight leg a new route ends in is
            ``robots[robot].replanner.final_leg_m``.
        """
        routes = {}
        xy = np.asarray(xy, dtype=float)
        yaw = np.asarray(yaw, dtype=float)
        for i, r in enumerate(self.robots):
            if not active[i]:
                continue
            if height_scan is not None and r.localizer is not None and self.cfg.localize == "map":
                scan = np.asarray(height_scan[i], dtype=float).reshape(-1, 3)
                scan = scan[np.all(np.isfinite(scan), axis=1)]
                r.localizer.add_scan(_to_frame(scan[:, :2], xy[i], float(yaw[i])), scan[:, 2])
                result = r.localizer.correct()
                r.matches[result.reason or "applied"] += 1
            if object_hits is not None and r.localizer is not None and r.localizer.obstacle_distance is not None:
                hits = np.asarray(object_hits[i], dtype=float).reshape(-1, 3)
                hits = hits[np.all(np.isfinite(hits), axis=1)]
                result = r.localizer.correct_objects(_to_frame(hits[:, :2], xy[i], float(yaw[i])), hits[:, 2])
                r.object_matches[result.reason or "applied"] += 1
            if map_hits is not None and r.map is not None:
                hits = np.asarray(map_hits[i], dtype=float).reshape(-1, 3)
                hits = hits[np.all(np.isfinite(hits), axis=1)]
                where_xy, where_yaw = xy[i], float(yaw[i])
                if r.localizer is not None:
                    est = r.localizer.pose
                    where_xy, where_yaw = est[:2], float(est[2])
                    local = _to_frame(hits[:, :2], xy[i], float(yaw[i]))
                    hits = np.column_stack([_to_world(local, where_xy, where_yaw), hits[:, 2]])
                r.map.add_hits(hits, where_xy)
                r.traversability.update(
                    r.map.elevation(), r.map.obstacles(), tolerance_m=self.cfg.map.elevation_tolerance_m
                )
                plan = r.replanner.step(where_xy, float(progress[i]), float(t))
                if plan is not None:
                    routes[i] = plan.path_xy
                    r.routes.append((float(t), plan.path_xy.copy()))
        return routes

    # ------------------------------------------------------------------------------------------ results
    def robot_summary(self, robot: int, until_t: float | None = None) -> dict:
        """What robot ``robot`` sensed, for the walk's summary: re-plans and its map (with
        :attr:`OnboardCfg.replan`), the error of its pose estimate up to ``until_t`` [s] (with
        :attr:`OnboardCfg.localize`)."""
        r = self.robots[robot]
        out: dict = {}
        if r.replanner is not None:
            route = r.replanner.route_xy
            out["replans"] = r.replanner.replans
            out["replan_attempts"] = len(r.replanner.events)
            out["replan_events"] = [e.to_dict() for e in r.replanner.events]
            out["final_route_length_m"] = round(float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1))), 2)
            out["mapped_obstacle_cells"] = int(r.map.found_cells(self.open_cells).sum())
            out["cleared_obstacle_cells"] = int(r.map.cleared_cells().sum())
            out["map_cells_seen"] = int(r.map.seen.sum())
        if r.localizer is not None:
            errors = np.array([e for e in r.errors if until_t is None or e[0] <= until_t + 1e-9]).reshape(-1, 3)
            loc = {"mode": self.cfg.localize, "restarts": r.restarts, "matches": dict(r.matches)}
            if self.matching_objects:
                loc["object_matches"] = dict(r.object_matches)
            if len(errors):
                pos, head = errors[:, 1], np.degrees(errors[:, 2])
                loc.update(
                    {
                        "error_mean_m": round(float(pos.mean()), 3),
                        "error_p95_m": round(float(np.percentile(pos, 95)), 3),
                        "error_max_m": round(float(pos.max()), 3),
                        "error_final_m": round(float(pos[-1]), 3),
                        "heading_error_mean_deg": round(float(head.mean()), 2),
                        "heading_error_max_deg": round(float(head.max()), 2),
                    }
                )
            out["localization"] = loc
        return out

    def summary(self, until_t: list[float | None] | None = None) -> dict:
        """Totals over the robots (``until_t`` per robot: see :meth:`robot_summary`) and the settings."""
        per = [self.robot_summary(i, None if until_t is None else until_t[i]) for i in range(len(self.robots))]
        out: dict = {
            "replan": self.cfg.replan,
            "localize": self.cfg.localize,
            "settings": self.cfg.to_dict(),
        }
        if self.cfg.replan:
            out["replans_total"] = int(sum(p["replans"] for p in per))
            out["robots_replanned"] = int(sum(p["replans"] > 0 for p in per))
            out["mapped_obstacle_cells_mean"] = round(float(np.mean([p["mapped_obstacle_cells"] for p in per])), 1)
        if self.localizing:
            means = [p["localization"].get("error_mean_m") for p in per]
            finals = [p["localization"].get("error_final_m") for p in per]
            maxes = [p["localization"].get("error_max_m") for p in per]
            if all(v is not None for v in means):
                out["localization_error_mean_m"] = round(float(np.mean(means)), 3)
                out["localization_error_final_mean_m"] = round(float(np.mean(finals)), 3)
                out["localization_error_max_m"] = round(float(np.max(maxes)), 3)
            out["matches"] = dict(sum((self.robots[i].matches for i in range(len(self.robots))), Counter()))
            if self.matching_objects:
                out["object_matches"] = dict(sum((r.object_matches for r in self.robots), Counter()))
        return out
