"""Path-following velocity command: pure pursuit on a planned route -> ``(vx, vy, yaw_rate)`` in the base frame."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower, VelocityLimits

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import PathFollowCommandCfg

logger = logging.getLogger(__name__)


PoseSource = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""``(true xy (N, 2), true yaw (N,), restarted (N,)) -> (xy, yaw)``: the poses the followers steer by. ``restarted``
marks the envs put down at a new pose since the last call (the first step, a respawn)."""


@dataclass
class Route:
    """One route of the command: points, arclength and terrain height under them (numpy), and its final leg."""

    xy: np.ndarray
    """Points ``(K, 2)`` [m, world]."""
    s: np.ndarray
    """Arclength at each point ``(K,)`` [m]."""
    z: np.ndarray
    """Terrain height under each point ``(K,)`` [m]."""
    final_leg_m: float = 0.0
    """Length of the straight leg the route ends in [m] (0: none; see
    :class:`~drone_lab.teaming.follower.PurePursuitFollower`)."""

    @classmethod
    def from_points(cls, xy: np.ndarray, z: np.ndarray, final_leg_m: float = 0.0) -> Route:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        return cls(xy, s, np.asarray(z, dtype=float).ravel(), float(final_leg_m))

    @property
    def length(self) -> float:
        """Length [m]."""
        return float(self.s[-1])


def _env_id_list(env_ids: torch.Tensor | Sequence[int] | slice | None, num_envs: int) -> list[int]:
    if env_ids is None:
        return list(range(num_envs))
    if isinstance(env_ids, slice):
        return list(range(num_envs))[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return [int(i) for i in env_ids.flatten().tolist()]
    return [int(i) for i in env_ids]


class PathFollowCommand(CommandTerm):
    """Follows a planned route with :class:`drone_lab.teaming.follower.PurePursuitFollower` (one per env).

    Public state (read by the reset event, the terminations and ``scripts/rescue_finale.py``):

    * :attr:`command` -- ``(num_envs, 3)`` body-frame ``(vx, vy, yaw_rate)``, clipped to the policy's ranges.
    * :attr:`path_xy`, :attr:`path_z`, :attr:`path_s`, :attr:`path_length` -- the planned route (numpy).
    * :attr:`routes` -- the route each env follows now: the planned one, or the one :meth:`set_route` gave it (a
      robot that planned again on its own map). A respawn after a fall keeps the env's route; every other reset
      (the start of an episode) goes back to the planned one.
    * :attr:`final_leg_m` -- the straight leg each env's route ends in (0: none): on a leg at least the look-ahead
      long the robot stops at the line across its end, else within ``goal_tolerance_m`` of the end.
    * :attr:`person_xy` -- where the person is.
    * :attr:`progress_s`, :attr:`cross_track`, :attr:`distance_to_goal`, :attr:`goal_reached`,
      :attr:`time_at_goal`, :attr:`target_w` -- follower state per env, on the env's own route.
    * :attr:`respawn_s` -- arclength where each env was (re)spawned last.
    * :attr:`pose_source` -- None: the followers steer by the robots' true poses; else the poses it returns (e.g. a
      localization estimate). :attr:`follow_xy` / :attr:`follow_yaw` hold the poses of the last step.
    """

    cfg: PathFollowCommandCfg

    def __init__(self, cfg: PathFollowCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self._terrain_query = None
        path_xy, path_z, final_leg_m, person_xy, source = self._resolve_route()
        self.route_source = source
        self.planned_route = Route.from_points(path_xy, path_z, final_leg_m)
        self.path_xy = self.planned_route.xy
        self.path_s = self.planned_route.s
        self.path_length = self.planned_route.length
        self.path_z = self.planned_route.z
        self.person_xy = person_xy
        self.follower_cfg = FollowerCfg(
            cruise_speed=cfg.cruise_speed,
            min_speed=min(cfg.min_speed, cfg.cruise_speed),
            lookahead_m=cfg.lookahead_m,
            lateral_gain=cfg.lateral_gain,
            max_lateral_speed=cfg.max_lateral_speed,
            max_yaw_rate=cfg.max_yaw_rate,
            goal_tolerance_m=cfg.goal_tolerance_m,
            limits=VelocityLimits.from_ranges(cfg.ranges),
        )
        self.followers = [
            PurePursuitFollower(path_xy, self.follower_cfg, self.planned_route.final_leg_m)
            for _ in range(self.num_envs)
        ]
        n = self.num_envs
        self.routes = [self.planned_route] * n
        self.pose_source: PoseSource | None = None
        self.follow_xy = np.zeros((n, 2))
        self.follow_yaw = np.zeros(n)
        self._restarted = np.ones(n, dtype=bool)
        self.vel_command_b = torch.zeros(n, 3, device=self.device)
        self.progress_s = np.zeros(n)
        self.cross_track = np.zeros(n)
        self.distance_to_goal = np.full(n, self.path_length)
        self.heading_error = np.zeros(n)
        self.goal_reached = np.zeros(n, dtype=bool)
        self.time_at_goal = np.zeros(n)
        self.respawn_s = np.zeros(n)
        self.target_w = torch.zeros(n, 3, device=self.device)
        self.modes = ["track"] * n
        self.standing_height = float(self.robot.cfg.init_state.pos[2])
        self.metrics["progress"] = torch.zeros(n, device=self.device)
        self.metrics["cross_track"] = torch.zeros(n, device=self.device)
        self.metrics["distance_to_goal"] = torch.zeros(n, device=self.device)
        self._set_route_markers(self.planned_route)
        logger.info(str(self))

    def __str__(self) -> str:
        return (
            "PathFollowCommand:\n"
            f"\tRoute            : {len(self.path_xy)} points, {self.path_length:.1f} m ({self.route_source})\n"
            f"\tStart / end [m]  : {self.path_xy[0].round(2).tolist()} -> {self.path_xy[-1].round(2).tolist()}\n"
            f"\tPerson [m]       : {np.round(self.person_xy, 2).tolist()}\n"
            f"\tFinal leg [m]    : {self.planned_route.final_leg_m:g}\n"
            f"\tCruise speed     : {self.cfg.cruise_speed} m/s, look-ahead {self.cfg.lookahead_m} m\n"
            f"\tCommand ranges   : vx {self.cfg.ranges.lin_vel_x}, vy {self.cfg.ranges.lin_vel_y}, "
            f"yaw rate {self.cfg.ranges.ang_vel_z}"
        )

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """Body-frame velocity command ``(vx, vy, yaw_rate)``. Shape is (num_envs, 3)."""
        return self.vel_command_b

    @property
    def final_leg_m(self) -> np.ndarray:
        """The straight leg each env's route ends in [m] (0: none). Shape is (num_envs,)."""
        return np.array([r.final_leg_m for r in self.routes])

    """
    Route
    """

    def _terrain(self):
        """Exact height query on the stage terrain mesh (built lazily)."""
        if self._terrain_query is None:
            from drone_lab.mapping import MeshHeightQuery
            from drone_lab.tasks.survey.mdp.terrain_utils import terrain_mesh_from_stage

            mesh = terrain_mesh_from_stage(self.cfg.terrain_prim_path)
            if mesh is None:
                raise RuntimeError(f"no terrain mesh under '{self.cfg.terrain_prim_path}'")
            self._terrain_mesh = mesh
            self._terrain_query = MeshHeightQuery(*mesh)
        return self._terrain_query

    def terrain_height(self, xy: np.ndarray) -> np.ndarray:
        """Terrain height under world points (N, 2) from the stage mesh [m]."""
        z = self._terrain()(np.asarray(xy, dtype=float).reshape(-1, 2))
        return np.nan_to_num(z, nan=0.0)

    def _resolve_route(self):
        """``(points, heights, final leg [m], person, source)`` of the planned route (see the config)."""
        cfg = self.cfg
        path_xy = path_z = person = None
        final_leg_m = cfg.final_leg_m
        if cfg.path_xy is not None:
            path_xy = np.asarray(cfg.path_xy, dtype=float).reshape(-1, 2)
            path_z = None if cfg.path_z is None else np.asarray(cfg.path_z, dtype=float).ravel()
            source = "given route"
        elif cfg.path_file:
            data = json.loads(Path(cfg.path_file).expanduser().read_text())
            path_xy = np.asarray(data["path_xy"], dtype=float).reshape(-1, 2)
            path_z = np.asarray(data["path_z"], dtype=float).ravel() if data.get("path_z") is not None else None
            person = data.get("person_xy")
            # the approach the route ends in: the file's own, or its plan's (plan.json)
            approach = data.get("approach") or (data.get("plan") or {}).get("approach")
            if approach:
                final_leg_m = float(approach["leg_m"])
            source = f"route file {cfg.path_file}"
        else:
            path_xy, path_z = self._plan_on_stage(cfg.start_xy, cfg.goal_xy)
            final_leg_m = 0.0  # plan_path's route ends wherever the free cell next to the person is
            person = cfg.goal_xy
            source = f"planned at start-up on the stage terrain ({cfg.plan_resolution} m)"
        if len(path_xy) == 0:
            raise ValueError("the route is empty")
        if path_z is None or len(path_z) != len(path_xy) or not np.all(np.isfinite(path_z)):
            path_z = self.terrain_height(path_xy)
        if cfg.person_xy is not None:
            person = cfg.person_xy
        person_xy = np.asarray(person if person is not None else path_xy[-1], dtype=float).ravel()[:2]
        return path_xy, path_z, final_leg_m, person_xy, source

    def _plan_on_stage(self, start_xy, goal_xy):
        """Plan on the terrain read back from the stage (used when no route is given, e.g. ``isaaclab play``)."""
        from drone_lab.mapping import GridSpec, ground_truth_map
        from drone_lab.teaming.inputs import DEFAULT_FOOTPRINT_RADII
        from drone_lab.teaming.planner import plan_path
        from drone_lab.teaming.traversability import Footprint, compute_traversability

        self._terrain()
        vertices, faces = self._terrain_mesh
        lo, hi = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
        grid = GridSpec.from_bounds(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), self.cfg.plan_resolution)
        z, _ = ground_truth_map(vertices, faces, grid, supersample=3, query=self._terrain_query)
        person = Footprint(float(goal_xy[0]), float(goal_xy[1]), DEFAULT_FOOTPRINT_RADII["person"], "person")
        tmap = compute_traversability(z, grid, footprints=[person])
        plan = plan_path(tmap, start_xy, goal_xy)
        if not plan.success:
            raise RuntimeError(f"rescue route planning failed: {plan.message}")
        logger.info("rescue route: %s", plan.message)
        return plan.path_xy, plan.path_z

    def route_pose(self, s: float, env_id: int | None = None) -> tuple[float, float, float, float]:
        """``(x, y, terrain z, yaw)`` at arclength ``s`` of the route of ``env_id`` (None: the planned route); yaw =
        route direction a little ahead."""
        r = self.planned_route if env_id is None else self.routes[int(env_id)]
        s = float(np.clip(s, 0.0, r.length))
        x = float(np.interp(s, r.s, r.xy[:, 0]))
        y = float(np.interp(s, r.s, r.xy[:, 1]))
        z = float(np.interp(s, r.s, r.z))
        s2 = min(s + 0.5, r.length)
        if s2 - s < 1e-3:
            s, s2 = max(0.0, s2 - 0.5), s2
        x0, y0 = np.interp(s, r.s, r.xy[:, 0]), np.interp(s, r.s, r.xy[:, 1])
        x1, y1 = np.interp(s2, r.s, r.xy[:, 0]), np.interp(s2, r.s, r.xy[:, 1])
        yaw = math.atan2(y1 - y0, x1 - x0) if (abs(x1 - x0) + abs(y1 - y0)) > 1e-6 else 0.0
        return x, y, z, yaw

    def set_route(
        self, env_id: int, path_xy: np.ndarray, path_z: np.ndarray | None = None, final_leg_m: float = 0.0
    ) -> None:
        """Give env ``env_id`` a new route from where its robot is (e.g. after it planned again on its own map): a
        new follower at its start, progress 0, not at the goal. ``path_z``: terrain heights under the points (None:
        read from the stage terrain). ``final_leg_m``: the straight leg the route ends in [m] (0: none; e.g. the
        new plan's ``approach.leg_m``); a respawn after a fall keeps it with the route. Env 0's route is the one the
        route markers show."""
        i = int(env_id)
        xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
        if len(xy) < 2:
            raise ValueError("a route needs at least two points")
        z = self.terrain_height(xy) if path_z is None else np.asarray(path_z, dtype=float).ravel()
        if len(z) != len(xy):
            raise ValueError(f"{len(z)} heights for {len(xy)} route points")
        self._assign(i, Route.from_points(xy, z, final_leg_m))
        if i == 0:
            self._set_route_markers(self.routes[0])

    def _assign(self, i: int, route: Route) -> None:
        """Env ``i`` follows ``route`` from its start (with the route's final leg)."""
        # the follower first: one that refuses the route (a negative final leg) leaves the env as it was
        follower = PurePursuitFollower(route.xy, self.follower_cfg, route.final_leg_m)
        self.routes[i] = route
        self.followers[i] = follower
        self.progress_s[i] = 0.0
        self.goal_reached[i] = False
        self.time_at_goal[i] = 0.0
        self.cross_track[i] = 0.0
        self.distance_to_goal[i] = route.length
        self.modes[i] = "track"

    def _set_route_markers(self, route: Route) -> None:
        """Markers along ``route`` (every ``marker_spacing`` metres, slightly above the ground) and at its end."""
        step = np.median(np.diff(route.s)) if len(route.s) > 1 else 1.0
        k = max(1, int(round(self.cfg.marker_spacing / max(step, 1e-3))))
        pts = np.column_stack([route.xy[::k], route.z[::k] + 0.06])
        self._route_marker_points = torch.tensor(pts, dtype=torch.float32, device=self.device)
        goal = np.array([[route.xy[-1, 0], route.xy[-1, 1], route.z[-1] + 0.03]])
        self._goal_marker_points = torch.tensor(goal, dtype=torch.float32, device=self.device)

    def prepare_respawn(self, env_ids: torch.Tensor | Sequence[int] | slice | None) -> np.ndarray:
        """Decide where the reset envs (re)start on the route and remember it (:attr:`respawn_s`).

        A fall (an env that terminated without a time-out) respawns where it fell on its route,
        :attr:`cfg.respawn_backoff_m` behind the progress it had made, when :attr:`cfg.respawn_on_fall` is set;
        everything else starts at 0 on the planned route.
        """
        ids = _env_id_list(env_ids, self.num_envs)
        terminated = None
        tm = getattr(self._env, "termination_manager", None)
        if tm is not None:
            try:
                terminated = tm.terminated.detach().cpu().numpy()
            except Exception:  # before the first step
                terminated = None
        for i in ids:
            fell = bool(terminated[i]) if terminated is not None else False
            # a fall on a route of the robot's own respawns on it even at progress 0: it fell right after planning it
            on_own_route = self.routes[i] is not self.planned_route
            if self.cfg.respawn_on_fall and fell and (self.progress_s[i] > 0.0 or on_own_route):
                self.respawn_s[i] = max(0.0, self.progress_s[i] - self.cfg.respawn_backoff_m)
            else:
                self.respawn_s[i] = 0.0
                if self.routes[i] is not self.planned_route:
                    self._assign(i, self.planned_route)
                    if i == 0:
                        self._set_route_markers(self.planned_route)
        return self.respawn_s[ids]

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        self.metrics["progress"][:] = torch.as_tensor(
            self.progress_s / max(self.path_length, 1e-6), dtype=torch.float32, device=self.device
        )
        self.metrics["cross_track"][:] = torch.as_tensor(
            np.abs(self.cross_track), dtype=torch.float32, device=self.device
        )
        self.metrics["distance_to_goal"][:] = torch.as_tensor(
            self.distance_to_goal, dtype=torch.float32, device=self.device
        )

    def _resample_command(self, env_ids: Sequence[int] | slice):
        for i in _env_id_list(env_ids, self.num_envs):
            s0 = float(self.respawn_s[i])
            self.followers[i].reset(s0)
            self.progress_s[i] = s0
            self.goal_reached[i] = False
            self.time_at_goal[i] = 0.0
            self.cross_track[i] = 0.0
            self.modes[i] = "track"
            self._restarted[i] = True
        ids = torch.as_tensor(_env_id_list(env_ids, self.num_envs), dtype=torch.long, device=self.device)
        self.vel_command_b[ids] = 0.0

    def _update_command(self):
        pos = self.robot.data.root_pos_w.torch[:, :2].detach().cpu().numpy().astype(float)
        yaw = self.robot.data.heading_w.torch.detach().cpu().numpy().astype(float)
        if self.pose_source is not None:
            pos, yaw = self.pose_source(pos, yaw, self._restarted.copy())
        self._restarted[:] = False
        self.follow_xy[:] = pos
        self.follow_yaw[:] = yaw
        cmd = np.zeros((self.num_envs, 3))
        target = np.zeros((self.num_envs, 2))
        for i, f in enumerate(self.followers):
            out = f.compute(pos[i, 0], pos[i, 1], yaw[i])
            cmd[i] = (out.vx, out.vy, out.wz)
            target[i] = out.target_xy
            self.progress_s[i] = out.progress_m
            self.cross_track[i] = out.cross_track_m
            self.distance_to_goal[i] = out.distance_to_goal_m
            self.heading_error[i] = out.heading_error_rad
            self.modes[i] = out.mode
            self.goal_reached[i] = out.done
        self.time_at_goal = np.where(self.goal_reached, self.time_at_goal + self._env.step_dt, 0.0)
        self.vel_command_b[:] = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)
        ahead = self.progress_s + self.follower_cfg.lookahead_m
        tz = np.array([np.interp(ahead[i], r.s, r.z) for i, r in enumerate(self.routes)]) + 0.12
        self.target_w[:] = torch.as_tensor(np.column_stack([target, tz]), dtype=torch.float32, device=self.device)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "route_visualizer"):
                self.route_visualizer = VisualizationMarkers(self.cfg.route_visualizer_cfg)
                self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
            self.route_visualizer.set_visibility(True)
            self.target_visualizer.set_visibility(True)
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "route_visualizer"):
            self.route_visualizer.set_visibility(False)
            self.target_visualizer.set_visibility(False)
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # the robot may be de-initialized, and the buffers exist only after __init__ finished
        if not self.robot.is_initialized or not hasattr(self, "_route_marker_points"):
            return
        self.route_visualizer.visualize(translations=self._route_marker_points)
        self.goal_visualizer.visualize(translations=self._goal_marker_points)
        self.target_visualizer.visualize(translations=self.target_w)
