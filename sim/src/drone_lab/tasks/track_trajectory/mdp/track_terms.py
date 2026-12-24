"""Observations, reset, rewards and termination of the trajectory-tracking task, all in the world frame.

The observations can be in the world frame because the policy is rewarded for keeping its yaw at zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def reference_position_error(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    clip: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Drone minus reference position [m], clipped per axis."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    return torch.clamp(asset.data.root_pos_w.torch - term.ref_pos_w, -clip, clip)


def reference_velocity_error(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    clip: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Drone minus reference velocity [m/s], clipped per axis."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    return torch.clamp(asset.data.root_lin_vel_w.torch - term.ref_vel_w, -clip, clip)


def reference_lookahead(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    clip: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The look-ahead points as seen from the drone [m], clipped, ``(num_envs, 3 * L)``."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    return torch.clamp(term.lookahead_w - asset.data.root_pos_w.torch.unsqueeze(1), -clip, clip).flatten(1)


def reset_near_reference(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    command_name: str = "reference",
    position_noise: float = 0.3,
    attitude_noise: float = 0.26,
    velocity_noise: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Draw a new reference and put the drone near its start, with noise in [m], [rad] and [m/s, rad/s]."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    n = len(env_ids)
    term.sample_reference(env_ids)
    pos, vel = term.reference_at(torch.zeros(n, device=env.device), env_ids)

    def noise(scale: float) -> torch.Tensor:
        return (2.0 * torch.rand(n, 3, device=env.device) - 1.0) * scale

    quat = math_utils.quat_from_euler_xyz(*noise(attitude_noise).unbind(dim=1))
    pose = torch.cat([pos + noise(position_noise), quat], dim=-1)
    velocity = torch.cat([vel + noise(velocity_noise), noise(velocity_noise)], dim=-1)
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def reference_tracking_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-|p - p_ref|^2 / std^2)``."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    err = torch.sum(torch.square(asset.data.root_pos_w.torch - term.ref_pos_w), dim=1)
    return torch.exp(-err / std**2)


def reference_velocity_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    std: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-|v - v_ref|^2 / std^2)``."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    err = torch.sum(torch.square(asset.data.root_lin_vel_w.torch - term.ref_vel_w), dim=1)
    return torch.exp(-err / std**2)


def reference_too_far(
    env: ManagerBasedRLEnv,
    command_name: str = "reference",
    max_distance: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """True when the drone is more than ``max_distance`` [m] from the reference."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    return torch.linalg.norm(asset.data.root_pos_w.torch - term.ref_pos_w, dim=-1) > max_distance
