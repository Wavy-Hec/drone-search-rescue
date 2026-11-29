# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Reward terms of the locomotion tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

_ROBOT_CFG = SceneEntityCfg("robot")
"""Default ``asset_cfg`` of the terms below."""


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
