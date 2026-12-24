"""The moving reference of the trajectory-tracking task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

from drone_lab.reference import ReferenceBank

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import TrajectoryReferenceCommandCfg


class TrajectoryReferenceCommand(CommandTerm):
    """Moves one reference per environment along its trajectory. Positions are in the world frame.

    At a reset the event :func:`~.track_terms.reset_near_reference` runs first. It draws the new trajectory, because it
    places the drone on it. ``_resample_command`` then only restarts the clock.
    """

    cfg: TrajectoryReferenceCommandCfg

    def __init__(self, cfg: TrajectoryReferenceCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        n, device = self.num_envs, self.device
        self.bank = ReferenceBank(n, device=device)
        self.t = torch.zeros(n, device=device)  # since the reset [s]
        self.ref_pos_w = torch.zeros(n, 3, device=device)
        self.ref_vel_w = torch.zeros(n, 3, device=device)
        self.lookahead_w = torch.zeros(n, len(cfg.lookahead_times), 3, device=device)
        self.metrics["position_error"] = torch.zeros(n, device=device)
        self.metrics["velocity_error"] = torch.zeros(n, device=device)
        self._fresh = torch.zeros(n, dtype=torch.bool, device=device)  # drawn, but not flown yet
        self._lookahead_times = torch.tensor(cfg.lookahead_times, dtype=torch.float32, device=device)
        self._all_envs = torch.arange(n, device=device)
        self.sample_reference(self._all_envs)
        self._evaluate(self._all_envs)

    def __str__(self) -> str:
        cfg = self.cfg
        return (
            "TrajectoryReferenceCommand:\n"
            f"\tShapes        : {cfg.shape_weights if cfg.fixed_shape is None else cfg.fixed_shape}\n"
            f"\tSize [m]      : {cfg.size_range if cfg.fixed_size is None else cfg.fixed_size}\n"
            f"\tSpeed [m/s]   : {cfg.speed_range if cfg.fixed_speed is None else cfg.fixed_speed}\n"
            f"\tLook-ahead [s]: {cfg.lookahead_times}"
        )

    @property
    def command(self) -> torch.Tensor:
        """Reference position, velocity and look-ahead points, ``(num_envs, 6 + 3 * L)``."""
        return torch.cat([self.ref_pos_w, self.ref_vel_w, self.lookahead_w.flatten(1)], dim=-1)

    def sample_reference(self, env_ids: torch.Tensor) -> None:
        """Draw new trajectories, which the next reset keeps."""
        cfg = self.cfg
        self.bank.sample(
            env_ids,
            shape_weights=cfg.shape_weights,
            size_range=cfg.size_range,
            speed_range=cfg.speed_range,
            z_offset_range=cfg.z_offset_range,
            z_amp_range=cfg.z_amp_range,
            fixed_shape=cfg.fixed_shape,
            fixed_size=cfg.fixed_size,
            fixed_speed=cfg.fixed_speed,
            fixed_z_amp=cfg.fixed_z_amp,
        )
        self._fresh[env_ids] = True

    def reference_at(self, t: torch.Tensor, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Position and velocity of the references of ``env_ids`` at the times ``t``."""
        origin = self._env.scene.env_origins[env_ids]
        return origin + self.bank.position(t, env_ids), self.bank.velocity(t, env_ids)

    def _evaluate(self, env_ids: torch.Tensor):
        """Bring the reference and its look-ahead points to the current time."""
        t = self.t[env_ids]
        self.ref_pos_w[env_ids], self.ref_vel_w[env_ids] = self.reference_at(t, env_ids)
        num_ahead = len(self._lookahead_times)
        t_ahead = (t.unsqueeze(1) + self._lookahead_times.unsqueeze(0)).reshape(-1)
        ahead, _ = self.reference_at(t_ahead, env_ids.repeat_interleave(num_ahead))
        self.lookahead_w[env_ids] = ahead.view(len(env_ids), num_ahead, 3)

    def _update_metrics(self):
        pos_error = self.robot.data.root_pos_w.torch - self.ref_pos_w
        vel_error = self.robot.data.root_lin_vel_w.torch - self.ref_vel_w
        self.metrics["position_error"][:] = torch.linalg.norm(pos_error, dim=-1)
        self.metrics["velocity_error"][:] = torch.linalg.norm(vel_error, dim=-1)

    def _resample_command(self, env_ids: Sequence[int] | slice):
        env_ids = self._all_envs[env_ids]
        stale = env_ids[~self._fresh[env_ids]]
        if len(stale) > 0:
            self.sample_reference(stale)
        self._fresh[env_ids] = False
        self.t[env_ids] = 0.0
        self._evaluate(env_ids)

    def _update_command(self):
        self.t += self._env.step_dt
        self._evaluate(self._all_envs)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "reference_visualizer"):
            self.reference_visualizer = VisualizationMarkers(self.cfg.reference_visualizer_cfg)
        if hasattr(self, "reference_visualizer"):
            self.reference_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        # the first call can come before __init__ has finished
        if not self.robot.is_initialized or not hasattr(self, "lookahead_w"):
            return
        num_ahead = self.lookahead_w.shape[1]
        points = torch.cat([self.ref_pos_w, self.lookahead_w.reshape(-1, 3)])
        now = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        ahead = torch.ones(self.num_envs * num_ahead, dtype=torch.long, device=self.device)
        all_envs = self._env.scene._ALL_INDICES
        self.reference_visualizer.visualize(
            translations=points,
            marker_indices=torch.cat([now, ahead]),
            environment_ids=torch.cat([all_envs, all_envs.repeat_interleave(num_ahead)]),
        )
