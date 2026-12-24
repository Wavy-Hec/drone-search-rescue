"""Observation, reset, reward and termination of the survey task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from drone_lab.carrot import clamp_offset

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def position_relative_to_target(
    env: ManagerBasedRLEnv,
    command_name: str = "survey_target",
    max_offset: float | None = 1.0,
    per_axis_limit: tuple[float, float, float] | None = (1.0, 1.0, 1.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Drone position minus carrot position [m], clamped to what the policy saw in training.

    Takes the place of ``root_pos_w`` in the training task, where the goal is the env origin.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    target = env.command_manager.get_command(command_name)
    return clamp_offset(asset.data.root_pos_w.torch - target, max_offset, per_axis_limit)


def reset_root_to_path_start(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    command_name: str = "survey_target",
    position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Put the drone at the start of its path, level and at rest."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    num = len(env_ids)
    pos = term.path_start_w[env_ids] + torch.tensor(position_offset, device=env.device, dtype=torch.float32)
    zeros = torch.zeros(num, device=env.device)
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + float(yaw))
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=env.device), env_ids=env_ids)


def target_distance_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "survey_target",
    std: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-d^2 / std^2)`` for the distance ``d`` to the carrot."""
    asset: Articulation = env.scene[asset_cfg.name]
    target = env.command_manager.get_command(command_name)
    d2 = torch.sum(torch.square(asset.data.root_pos_w.torch - target), dim=1)
    return torch.exp(-d2 / std**2)


def survey_complete(env: ManagerBasedRLEnv, command_name: str = "survey_target", hold_s: float = 5.0) -> torch.Tensor:
    """True ``hold_s`` seconds after the carrot reached the end of the path."""
    term = env.command_manager.get_term(command_name)
    return term.done & (term.time_since_done >= hold_s)
