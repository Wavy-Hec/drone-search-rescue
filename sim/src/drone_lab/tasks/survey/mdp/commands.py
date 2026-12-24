"""The survey carrot: a target that moves along the survey path."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

from drone_lab.carrot import advance_carrot, interpolate_path, pad_paths, path_reference
from drone_lab.paths import Area, build_env_paths, waypoints_array
from drone_lab.terrain import terrain_area

from .terrain_utils import terrain_mesh_from_stage

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import SurveyCarrotCommandCfg

logger = logging.getLogger(__name__)


class SurveyCarrotCommand(CommandTerm):
    """Moves one carrot per environment along its survey path. Positions are in the world frame.

    With its velocity ``ref_vel_w`` and its look-ahead points ``lookahead_w`` the carrot is also the reference of a
    trajectory-tracking policy.
    """

    cfg: SurveyCarrotCommandCfg

    def __init__(self, cfg: SurveyCarrotCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]

        area = Area(*cfg.area) if cfg.area is not None else terrain_area(env.cfg.scene.terrain.terrain_generator)
        self.area = area.inset(cfg.area_margin)
        self.terrain_z_min, self.terrain_z_max = self._terrain_height_range()
        self.flight_altitude = self.terrain_z_max + float(cfg.altitude)
        custom = None
        if cfg.waypoints is not None:
            custom = waypoints_array(cfg.waypoints, default_z=self.flight_altitude)
        self.waypoints: list[np.ndarray] = build_env_paths(
            cfg.pattern,
            self.num_envs,
            self.area,
            cfg.spacing,
            self.flight_altitude,
            waypoints=custom,
            multi_env_mode=cfg.multi_env_mode,
            direction=cfg.direction,
            turn=cfg.turn,
            figure8_loops=cfg.figure8_loops,
        )
        self.path_points, self.path_arclength, self.path_length = pad_paths(
            self.waypoints, cfg.path_resolution, device=self.device
        )

        n, device = self.num_envs, self.device
        self.s = torch.zeros(n, device=device)  # arclength of the carrot [m]
        self.segment_index = torch.zeros(n, dtype=torch.long, device=device)
        self.speed = torch.zeros(n, device=device)  # in the last step [m/s]
        self.gate = torch.ones(n, device=device)  # below 1 while it slows down for the drone
        self.carrot_w = self.path_points[:, 0].clone()
        self.ref_vel_w = torch.zeros(n, 3, device=device)
        self.lookahead_w = self.carrot_w.unsqueeze(1).repeat(1, len(cfg.lookahead_times), 1)
        self.done = torch.zeros(n, dtype=torch.bool, device=device)  # at the end of the path
        self.time_since_done = torch.zeros(n, device=device)
        self.metrics["carrot_distance"] = torch.zeros(n, device=device)
        self.metrics["progress"] = torch.zeros(n, device=device)
        self._path_marker_points, self._path_marker_env_ids = self._path_markers()

        logger.info(str(self))

    def __str__(self) -> str:
        lengths = ", ".join(f"{v:.1f}" for v in self.path_length.tolist())
        return (
            "SurveyCarrotCommand:\n"
            f"\tPattern          : {self.cfg.pattern} (spacing {self.cfg.spacing} m, turn {self.cfg.turn})\n"
            f"\tArea [m]         : {self.area.as_tuple()}\n"
            f"\tTerrain z [m]    : {self.terrain_z_min:.2f} .. {self.terrain_z_max:.2f}\n"
            f"\tFlight z [m]     : {self.flight_altitude:.2f}\n"
            f"\tPath length [m]  : {lengths}\n"
            f"\tSpeed [m/s]      : {self.cfg.speed} (max lead {self.cfg.max_lead} m)"
        )

    @property
    def command(self) -> torch.Tensor:
        """Carrot position ``(num_envs, 3)``."""
        return self.carrot_w

    @property
    def ref_pos_w(self) -> torch.Tensor:
        """The carrot, under the name the terms of the trajectory-tracking task read."""
        return self.carrot_w

    @property
    def path_start_w(self) -> torch.Tensor:
        return self.path_points[:, 0]

    @property
    def progress(self) -> torch.Tensor:
        """Fraction of the path behind the carrot."""
        return self.s / self.path_length.clamp(min=1e-6)

    def _terrain_height_range(self) -> tuple[float, float]:
        """Lowest and highest terrain point of the area and of the band around it where the drone turns."""
        mesh = terrain_mesh_from_stage(self.cfg.terrain_prim_path)
        if mesh is None:
            logger.warning("No terrain mesh under '%s'; assuming flat ground at z=0.", self.cfg.terrain_prim_path)
            return 0.0, 0.0
        vertices, _ = mesh
        inside = self.area.inset(-0.5 * self.cfg.spacing - 0.5).contains(vertices[:, :2])
        z = vertices[inside, 2] if np.any(inside) else vertices[:, 2]
        return float(z.min()), float(z.max())

    def _path_markers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Points along all paths and the environment each one belongs to."""
        stride = max(1, int(round(self.cfg.marker_spacing / self.cfg.path_resolution)))
        points, env_ids = [], []
        for env_id in range(self.num_envs):
            unpadded = int(torch.count_nonzero(torch.diff(self.path_arclength[env_id]) > 0).item()) + 1
            points.append(self.path_points[env_id, :unpadded:stride])
            env_ids.append(torch.full((len(points[-1]),), env_id, dtype=torch.long, device=self.device))
        return torch.cat(points), torch.cat(env_ids)

    def _update_metrics(self):
        pos = self.robot.data.root_pos_w.torch
        self.metrics["carrot_distance"][:] = torch.linalg.norm(pos - self.carrot_w, dim=-1)
        self.metrics["progress"][:] = self.progress

    def _resample_command(self, env_ids: Sequence[int] | slice):
        self.s[env_ids] = 0.0
        self.segment_index[env_ids] = 0
        self.speed[env_ids] = 0.0
        self.gate[env_ids] = 1.0
        self.carrot_w[env_ids] = self.path_points[env_ids, 0]
        self.ref_vel_w[env_ids] = 0.0
        self.lookahead_w[env_ids] = self.path_points[env_ids, 0].unsqueeze(1)
        self.done[env_ids] = False
        self.time_since_done[env_ids] = 0.0

    def _update_command(self):
        cfg, dt = self.cfg, self._env.step_dt
        path = self.path_points, self.path_arclength
        speed = cfg.speed
        if cfg.max_accel is not None:
            # from the speed it really moved at, which may be lower because it waited for the drone
            dv = cfg.max_accel * dt
            speed = self.speed + torch.clamp(cfg.speed - self.speed, -dv, dv)
        drone_pos = self.robot.data.root_pos_w.torch
        s, carrot, gate = advance_carrot(self.s, *path, drone_pos, speed, dt, cfg.max_lead, cfg.slow_lead)
        ref_vel, lookahead = path_reference(*path, self.s, s, dt, cfg.lookahead_times)
        _, segment_index = interpolate_path(*path, s)
        self.time_since_done += self.done.float() * dt
        self.done |= s >= self.path_length - 1e-4
        self.speed[:] = (s - self.s) / dt
        self.s[:] = s
        self.segment_index[:] = segment_index
        self.gate[:] = gate
        self.carrot_w[:] = carrot
        self.ref_vel_w[:] = ref_vel
        self.lookahead_w[:] = lookahead

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "carrot_visualizer"):
            self.carrot_visualizer = VisualizationMarkers(self.cfg.carrot_visualizer_cfg)
            self.path_visualizer = VisualizationMarkers(self.cfg.path_visualizer_cfg)
        if hasattr(self, "carrot_visualizer"):
            self.carrot_visualizer.set_visibility(debug_vis)
            self.path_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        # the first call can come before __init__ has finished
        if not self.robot.is_initialized or not hasattr(self, "_path_marker_points"):
            return
        self.carrot_visualizer.visualize(translations=self.carrot_w, environment_ids=self._env.scene._ALL_INDICES)
        self.path_visualizer.visualize(translations=self._path_marker_points, environment_ids=self._path_marker_env_ids)
