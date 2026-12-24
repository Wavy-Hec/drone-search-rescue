# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Velocity commands drawn from a weighted mixture of modes such as standing, turning and walking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import MixedVelocityCommandCfg, VelocityModeCfg


def mode_tensors(
    modes: dict[str, VelocityModeCfg], device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weights (M,), lower and upper bounds (M, 3) of ``(vx, vy, yaw_rate)`` and ``yaw_either_way`` flags (M,)."""
    for name, mode in modes.items():
        if not mode.weight > 0.0:
            raise ValueError(f"velocity mode '{name}' needs a positive weight, got {mode.weight}")
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            lo, hi = getattr(mode, axis)
            if lo > hi:
                raise ValueError(f"velocity mode '{name}': {axis} range {(lo, hi)} is empty")
    weights = torch.tensor([m.weight for m in modes.values()], dtype=torch.float32, device=device)
    low = torch.tensor(
        [[m.lin_vel_x[0], m.lin_vel_y[0], m.ang_vel_z[0]] for m in modes.values()], dtype=torch.float32, device=device
    )
    high = torch.tensor(
        [[m.lin_vel_x[1], m.lin_vel_y[1], m.ang_vel_z[1]] for m in modes.values()], dtype=torch.float32, device=device
    )
    either_way = torch.tensor([m.yaw_either_way for m in modes.values()], dtype=torch.bool, device=device)
    return weights, low, high, either_way


def sample_mixed_commands(
    weights: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    either_way: torch.Tensor,
    num: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``num`` commands from the tensors of :func:`mode_tensors`: the commands (num, 3) and their modes (num,)."""
    if num == 0:
        return low.new_zeros((0, 3)), torch.zeros(0, dtype=torch.long, device=low.device)
    mode = torch.multinomial(weights, num, replacement=True, generator=generator)
    u = torch.rand(num, 3, device=low.device, generator=generator)
    command = low[mode] + u * (high[mode] - low[mode])
    flip = either_way[mode] & (torch.rand(num, device=low.device, generator=generator) < 0.5)
    command[:, 2] = torch.where(flip, -command[:, 2], command[:, 2])
    return command, mode


class MixedVelocityCommand(UniformVelocityCommand):
    """Isaac Lab's velocity command with another draw. ``mode`` is the index of each env's mode in ``cfg.modes``."""

    cfg: MixedVelocityCommandCfg

    def __init__(self, cfg: MixedVelocityCommandCfg, env: ManagerBasedEnv):
        """Check that every mode stays within the command ranges and keep the modes as tensors."""
        if cfg.heading_command:
            raise ValueError("MixedVelocityCommand draws yaw rates directly: set heading_command=False")
        for name, mode in cfg.modes.items():
            for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                (lo, hi), (rlo, rhi) = getattr(mode, axis), getattr(cfg.ranges, axis)
                if axis == "ang_vel_z" and mode.yaw_either_way:  # the range mirrored about zero is drawn too
                    lo, hi = min(lo, -hi), max(hi, -lo)
                if lo < rlo or hi > rhi:
                    raise ValueError(
                        f"velocity mode '{name}': {axis} {(lo, hi)} exceeds the command range {(rlo, rhi)}"
                    )
        super().__init__(cfg, env)
        self._weights, self._low, self._high, self._either_way = mode_tensors(cfg.modes, self.device)
        self._standing = (self._low == 0.0).all(dim=1) & (self._high == 0.0).all(dim=1)
        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def __str__(self) -> str:
        """The command's settings and modes, which Isaac Lab prints at the start."""
        msg = "MixedVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        total = sum(m.weight for m in self.cfg.modes.values())
        for name, m in self.cfg.modes.items():
            yaw = f"+-{m.ang_vel_z}" if m.yaw_either_way else f"{m.ang_vel_z}"
            msg += f"\tMode {name:<10s}: {m.weight / total:5.1%}, vx {m.lin_vel_x}, vy {m.lin_vel_y}, yaw rate {yaw}\n"
        return msg.rstrip("\n")

    def episode_tracking_errors(self, env_ids: Sequence[int] | slice) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean planar [m/s] and yaw-rate [rad/s] tracking errors of the running episodes, one value per env.

        For the curriculum, which runs before the command's reset writes the episode's means into ``metrics``.
        """
        steps = self._step_count[env_ids].clamp_min(1.0)
        return self._error_xy_sum[env_ids] / steps, self._error_yaw_sum[env_ids] / steps

    def _resample_command(self, env_ids: Sequence[int] | slice):
        num = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        command, mode = sample_mixed_commands(self._weights, self._low, self._high, self._either_way, num)
        self.vel_command_b[env_ids] = command
        self.mode[env_ids] = mode
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = self._standing[mode]
