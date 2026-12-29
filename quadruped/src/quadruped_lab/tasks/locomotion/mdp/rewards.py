# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Rewards of the rubble task: keep to the command, keep the trunk level, and walk with calm, clear steps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import normalize, quat_apply

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import ContactSensor

_ROBOT_CFG = SceneEntityCfg("robot")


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
    """Penalize walking faster than commanded: the squared planar speed beyond the command plus ``margin`` [m/s].

    ``track_lin_vel_xy_exp`` is flat far from the command, so a robot that runs away downhill gains hardly
    anything there by slowing down.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    commanded = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return torch.square(torch.clamp(speed - commanded - margin, min=0.0))


def _is_told_to_move(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1


def stands_still(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward all feet on the ground while the robot is told to stand. Without it the robot marches on the spot."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    on_ground = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    return (on_ground.all(dim=1) & ~_is_told_to_move(env, command_name)).float()


def hasty_steps(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, shortest: float) -> torch.Tensor:
    """Penalize a foot that was in the air, or on the ground, for less than this time [s]: the share that is missing.

    Without it the policy finds that many tiny steps are the easiest way to follow a command, and shuffles.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    feet = sensor_cfg.body_ids
    landed = sensor.compute_first_contact(env.step_dt).torch[:, feet]
    lifted = sensor.compute_first_air(env.step_dt).torch[:, feet]
    in_air = sensor.data.last_air_time.torch[:, feet]
    on_ground = sensor.data.last_contact_time.torch[:, feet]
    missing = landed * (1.0 - in_air / shortest).clamp(min=0.0) + lifted * (1.0 - on_ground / shortest).clamp(min=0.0)
    return missing.sum(dim=1) * _is_told_to_move(env, command_name)


class StepHeight(ManagerTermBase):
    """Penalize steps that are too low or too high, when the foot lands: the squared error relative to ``target`` [m].

    The height of a step is that of its highest point above the ground where it began or ended, whichever is higher.
    So it also holds on stairs, and nothing has to know the ground under the feet.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        feet = len(cfg.params["asset_cfg"].body_ids)
        self._start = torch.zeros(env.num_envs, feet, device=env.device)  # where the foot last stood
        self._top = torch.full_like(self._start, -torch.inf)  # its highest point since then, or nothing on the ground

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._top[slice(None) if env_ids is None else env_ids] = -torch.inf

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        target: float,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = _ROBOT_CFG,
    ) -> torch.Tensor:
        height = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
        on_ground = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
        landed = on_ground & torch.isfinite(self._top)
        step = self._top - torch.maximum(self._start, height)
        error = torch.where(landed, torch.square(step / target - 1.0), 0.0)
        self._start = torch.where(on_ground, height, self._start)
        self._top = torch.where(on_ground, -torch.inf, torch.maximum(self._top, height))
        return error.sum(dim=1) * _is_told_to_move(env, command_name)
