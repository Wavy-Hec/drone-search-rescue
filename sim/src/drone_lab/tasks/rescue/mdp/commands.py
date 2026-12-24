"""The velocity command that makes a legged robot follow a route."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

from drone_lab.mapping import GridSpec, MeshHeightQuery, ground_truth_map
from drone_lab.tasks.survey.mdp.terrain_utils import terrain_mesh_from_stage
from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower, VelocityLimits
from drone_lab.teaming.inputs import DEFAULT_FOOTPRINT_RADII
from drone_lab.teaming.planner import plan_path
from drone_lab.teaming.traversability import Footprint, compute_traversability

from .route import Route

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import PathFollowCommandCfg

logger = logging.getLogger(__name__)

# (true xy (N, 2), true yaw (N,), restarted (N,)) -> (xy, yaw) to steer by. ``restarted`` marks the robots that were put
# down at a new place since the last call.
PoseSource = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class PathFollowCommand(CommandTerm):
    """Follows one route per environment and commands ``(vx, vy, yaw rate)`` in the robot's frame.

    Every episode starts on the planned route. :meth:`set_route` gives a robot another one, for example after it planned
    again on its own map, and it keeps that route when it falls. The followers steer by the true poses unless
    ``pose_source`` is set.
    """

    cfg: PathFollowCommandCfg

    def __init__(self, cfg: PathFollowCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.standing_height = float(self.robot.cfg.init_state.pos[2])
        self.planned_route, self.person_xy = self._resolve_route()
        self.path_length = self.planned_route.length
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
        self.pose_source: PoseSource | None = None

        n = self.num_envs
        self.routes = [self.planned_route] * n
        self.followers = [self._follower(self.planned_route) for _ in range(n)]
        self.vel_command_b = torch.zeros(n, 3, device=self.device)
        self.target_w = torch.zeros(n, 3, device=self.device)  # what the followers steer at
        self.follow_xy = np.zeros((n, 2))  # the poses they steer by
        self.follow_yaw = np.zeros(n)
        self.progress_s = np.zeros(n)  # [m]
        self.cross_track = np.zeros(n)  # [m]
        self.distance_to_goal = np.full(n, self.path_length)
        self.goal_reached = np.zeros(n, dtype=bool)
        self.time_at_goal = np.zeros(n)
        self.modes = ["track"] * n
        self.respawn_s = np.zeros(n)  # where on its route each robot was last put down [m]
        self._restarted = np.ones(n, dtype=bool)
        for name in ("progress", "cross_track", "distance_to_goal"):
            self.metrics[name] = torch.zeros(n, device=self.device)
        self._set_route_markers(self.planned_route)
        logger.info(str(self))

    def __str__(self) -> str:
        route, cfg = self.planned_route, self.cfg
        return (
            "PathFollowCommand:\n"
            f"\tRoute            : {len(route.xy)} points, {route.length:.1f} m\n"
            f"\tStart / end [m]  : {route.xy[0].round(2).tolist()} -> {route.xy[-1].round(2).tolist()}\n"
            f"\tPerson [m]       : {np.round(self.person_xy, 2).tolist()}\n"
            f"\tFinal leg [m]    : {route.final_leg_m:g}\n"
            f"\tCruise speed     : {cfg.cruise_speed} m/s, look-ahead {cfg.lookahead_m} m\n"
            f"\tCommand ranges   : vx {cfg.ranges.lin_vel_x}, vy {cfg.ranges.lin_vel_y}, "
            f"yaw rate {cfg.ranges.ang_vel_z}"
        )

    @property
    def command(self) -> torch.Tensor:
        """``(vx, vy, yaw rate)`` in the robot's frame, ``(num_envs, 3)``."""
        return self.vel_command_b

    @property
    def final_leg_m(self) -> np.ndarray:
        """Length of the straight piece each robot's route ends in [m] (0: none)."""
        return np.array([route.final_leg_m for route in self.routes])

    @cached_property
    def _terrain_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        mesh = terrain_mesh_from_stage(self.cfg.terrain_prim_path)
        if mesh is None:
            raise RuntimeError(f"no terrain mesh under '{self.cfg.terrain_prim_path}'")
        return mesh

    @cached_property
    def _terrain_query(self) -> MeshHeightQuery:
        return MeshHeightQuery(*self._terrain_mesh)

    def terrain_height(self, xy: np.ndarray) -> np.ndarray:
        """Height of the simulated terrain [m] at the points ``(N, 2)``, 0 beside it."""
        return np.nan_to_num(self._terrain_query(np.asarray(xy, dtype=float).reshape(-1, 2)), nan=0.0)

    def _resolve_route(self) -> tuple[Route, np.ndarray]:
        """The planned route and where the person is."""
        cfg = self.cfg
        person, final_leg_m = None, cfg.final_leg_m
        if cfg.path_xy is not None:
            xy, z = cfg.path_xy, cfg.path_z
        elif cfg.path_file:
            data = json.loads(Path(cfg.path_file).expanduser().read_text())
            xy, z, person = data["path_xy"], data.get("path_z"), data.get("person_xy")
            approach = data.get("approach") or (data.get("plan") or {}).get("approach")  # in plan.json under "plan"
            if approach:
                final_leg_m = float(approach["leg_m"])
        else:
            xy, z = self._plan_on_stage()
            person, final_leg_m = cfg.goal_xy, 0.0  # plan_path ends at the free cell nearest the person
        if len(xy) == 0:
            raise ValueError("the route is empty")
        if z is None or len(z) != len(xy) or not np.all(np.isfinite(np.asarray(z, dtype=float))):
            z = self.terrain_height(xy)
        if cfg.person_xy is not None:
            person = cfg.person_xy
        elif person is None:
            person = xy[-1]
        return Route.from_points(xy, z, final_leg_m), np.asarray(person, dtype=float).ravel()[:2]

    def _plan_on_stage(self) -> tuple[np.ndarray, np.ndarray]:
        """Points and heights of a route over the simulated terrain, for ``isaaclab play``."""
        cfg = self.cfg
        vertices, faces = self._terrain_mesh
        (x_min, y_min), (x_max, y_max) = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
        grid = GridSpec.from_bounds(float(x_min), float(x_max), float(y_min), float(y_max), cfg.plan_resolution)
        elevation, _ = ground_truth_map(vertices, faces, grid, supersample=3, query=self._terrain_query)
        person = Footprint(float(cfg.goal_xy[0]), float(cfg.goal_xy[1]), DEFAULT_FOOTPRINT_RADII["person"], "person")
        plan = plan_path(compute_traversability(elevation, grid, footprints=[person]), cfg.start_xy, cfg.goal_xy)
        if not plan.success:
            raise RuntimeError(f"rescue route planning failed: {plan.message}")
        logger.info("rescue route: %s", plan.message)
        return plan.path_xy, plan.path_z

    def route_pose(self, s: float, env_id: int | None = None) -> tuple[float, float, float, float]:
        """``(x, y, terrain z, yaw)`` at arclength ``s`` of the route of ``env_id`` (None: the planned route)."""
        route = self.planned_route if env_id is None else self.routes[env_id]
        return route.pose_at(s)

    def set_route(
        self, env_id: int, path_xy: np.ndarray, path_z: np.ndarray | None = None, final_leg_m: float = 0.0
    ) -> None:
        """Give a robot a new route that starts where it is. ``path_z`` None: heights of the simulated terrain."""
        xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
        if len(xy) < 2:
            raise ValueError("a route needs at least two points")
        z = self.terrain_height(xy) if path_z is None else np.asarray(path_z, dtype=float).ravel()
        if len(z) != len(xy):
            raise ValueError(f"{len(z)} heights for {len(xy)} route points")
        self._assign(int(env_id), Route.from_points(xy, z, final_leg_m))

    def _follower(self, route: Route) -> PurePursuitFollower:
        return PurePursuitFollower(route.xy, self.follower_cfg, route.final_leg_m)

    def _assign(self, i: int, route: Route) -> None:
        self.followers[i] = self._follower(route)
        self.routes[i] = route
        self.distance_to_goal[i] = route.length
        self._restart(i, 0.0)
        if i == 0:  # the markers show the route of robot 0
            self._set_route_markers(route)

    def _restart(self, i: int, s: float) -> None:
        """Robot ``i`` follows its route from arclength ``s`` on."""
        self.followers[i].reset(s)
        self.progress_s[i] = s
        self.cross_track[i] = 0.0
        self.goal_reached[i] = False
        self.time_at_goal[i] = 0.0
        self.modes[i] = "track"

    def prepare_respawn(self, env_ids: Sequence[int]) -> np.ndarray:
        """Decide where on their routes the robots of ``env_ids`` start again [m], before the reset places them.

        After a fall that is a little behind the fall, otherwise the start of the planned route.
        """
        fell = self._env.termination_manager.terminated.cpu().numpy()
        for i in env_ids:
            on_own_route = self.routes[i] is not self.planned_route
            # a robot can fall right after it got its own route, still at progress 0
            if self.cfg.respawn_on_fall and fell[i] and (self.progress_s[i] > 0.0 or on_own_route):
                self.respawn_s[i] = max(0.0, self.progress_s[i] - self.cfg.respawn_backoff_m)
                continue
            self.respawn_s[i] = 0.0
            if on_own_route:
                self._assign(i, self.planned_route)
        return self.respawn_s[env_ids]

    def _resample_command(self, env_ids: Sequence[int] | slice):
        env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        for i in env_ids.tolist():
            self._restart(i, float(self.respawn_s[i]))
            self._restarted[i] = True
        self.vel_command_b[env_ids] = 0.0

    def _update_command(self):
        xy = self.robot.data.root_pos_w.torch[:, :2].detach().cpu().numpy().astype(float)
        yaw = self.robot.data.heading_w.torch.detach().cpu().numpy().astype(float)
        if self.pose_source is not None:
            xy, yaw = self.pose_source(xy, yaw, self._restarted.copy())
        self._restarted[:] = False
        self.follow_xy[:] = xy
        self.follow_yaw[:] = yaw
        command = np.zeros((self.num_envs, 3))
        target = np.zeros((self.num_envs, 3))
        for i, (route, follower) in enumerate(zip(self.routes, self.followers, strict=True)):
            out = follower.compute(xy[i, 0], xy[i, 1], yaw[i])
            command[i] = out.vx, out.vy, out.wz
            self.progress_s[i] = out.progress_m
            self.cross_track[i] = out.cross_track_m
            self.distance_to_goal[i] = out.distance_to_goal_m
            self.goal_reached[i] = out.done
            self.modes[i] = out.mode
            target[i, :2] = out.target_xy
            target[i, 2] = np.interp(out.progress_m + self.cfg.lookahead_m, route.s, route.z) + 0.12
        self.time_at_goal = np.where(self.goal_reached, self.time_at_goal + self._env.step_dt, 0.0)
        self.vel_command_b[:] = self._tensor(command)
        self.target_w[:] = self._tensor(target)

    def _update_metrics(self):
        self.metrics["progress"][:] = self._tensor(self.progress_s / max(self.path_length, 1e-6))
        self.metrics["cross_track"][:] = self._tensor(np.abs(self.cross_track))
        self.metrics["distance_to_goal"][:] = self._tensor(self.distance_to_goal)

    def _tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def _set_route_markers(self, route: Route) -> None:
        """Markers along ``route`` and at its end, a little above the ground."""
        step = np.median(np.diff(route.s)) if len(route.s) > 1 else 1.0
        k = max(1, int(round(self.cfg.marker_spacing / max(step, 1e-3))))
        self._route_marker_points = self._tensor(np.column_stack([route.xy[::k], route.z[::k] + 0.06]))
        self._goal_marker_points = self._tensor(np.array([[*route.xy[-1], route.z[-1] + 0.03]]))

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "route_visualizer"):
            self.route_visualizer = VisualizationMarkers(self.cfg.route_visualizer_cfg)
            self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
            self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
        if hasattr(self, "route_visualizer"):
            for visualizer in (self.route_visualizer, self.target_visualizer, self.goal_visualizer):
                visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        # the first call can come before __init__ has finished
        if not self.robot.is_initialized or not hasattr(self, "_route_marker_points"):
            return
        self.route_visualizer.visualize(translations=self._route_marker_points)
        self.goal_visualizer.visualize(translations=self._goal_marker_points)
        self.target_visualizer.visualize(translations=self.target_w)
