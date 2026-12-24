# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Reward terms of the locomotion tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import normalize, quat_apply

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

_ROBOT_CFG = SceneEntityCfg("robot")
"""Default ``asset_cfg`` of the terms below."""


def lean_l2(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = _ROBOT_CFG) -> torch.Tensor:
    """Penalize a trunk that is not parallel to the ground under it: the squared sine of the angle between the two.

    The ground is the plane that fits the height scan best. Isaac Lab's ``flat_orientation_l2`` measures against
    gravity and so punishes a robot that follows a slope as well.
    """
    hits = env.scene[sensor_cfg.name].data.ray_hits_w.torch
    seen = torch.isfinite(hits).all(dim=-1, keepdim=True)  # a ray that met nothing is inf
    hits = torch.where(seen, hits, 0.0)
    middle = hits.sum(dim=1, keepdim=True) / seen.sum(dim=1, keepdim=True).clamp(min=1)
    points = torch.where(seen, hits - middle, 0.0)
    xy, z = points[..., :2], points[..., 2:]
    rise = torch.linalg.solve(xy.mT @ xy + 1e-6 * torch.eye(2, device=xy.device), xy.mT @ z)[..., 0]  # per metre
    ground = normalize(torch.cat([-rise, torch.ones_like(rise[:, :1])], dim=1))
    up = torch.tensor([[0.0, 0.0, 1.0]], device=xy.device).expand(len(hits), 3)
    trunk = quat_apply(env.scene[asset_cfg.name].data.root_quat_w.torch, up)
    return 1.0 - torch.square((ground * trunk).sum(dim=1))


def lin_vel_overspeed_l2(
    env: ManagerBasedRLEnv, command_name: str, margin: float = 0.2, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
    """Penalize a planar speed above the commanded one by more than ``margin`` [m/s] using L2 squared kernel.

    ``max(|v_xy| - |command_xy| - margin, 0)^2``, with the base-frame planar velocity ``v_xy`` that
    ``track_lin_vel_xy_exp`` compares with the command. That exponential tracking reward is flat far from the command:
    a robot that runs away downhill at 2 m/s on a 0.7 m/s command loses hardly more of it at 3 m/s, so it holds no
    gradient towards slowing down. This term grows with the excess speed and is zero while the speed stays within
    ``margin`` of the command, so it does not compete with the tracking reward in normal walking.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    commanded = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return torch.square(torch.clamp(speed - commanded - margin, min=0.0))
