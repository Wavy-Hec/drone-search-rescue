"""Reset and termination of the rescue task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def reset_root_on_route(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    command_name: str = "base_velocity",
    xy_jitter: float = 0.0,
    yaw_jitter: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Put the robots on their routes at rest, facing along them.

    ``xy_jitter`` [m] and ``yaw_jitter`` [rad] spread several robots that start at the same place.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = env_ids.tolist()
    poses = np.array([term.route_pose(s, i) for s, i in zip(term.prepare_respawn(ids), ids, strict=True)])
    poses = torch.tensor(poses, dtype=torch.float32, device=env.device)
    num = len(ids)
    pos, yaw = poses[:, :3], poses[:, 3]
    pos[:, 2] += term.standing_height + term.cfg.spawn_height_offset
    if xy_jitter > 0:
        pos[:, :2] += (torch.rand(num, 2, device=env.device) * 2.0 - 1.0) * xy_jitter
    if yaw_jitter > 0:
        yaw += (torch.rand(num, device=env.device) * 2.0 - 1.0) * yaw_jitter
    zeros = torch.zeros(num, device=env.device)
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=env.device), env_ids=env_ids)


def route_complete(env: ManagerBasedRLEnv, command_name: str = "base_velocity", hold_s: float = 3.0) -> torch.Tensor:
    """True once the robot has stood at the end of its route for ``hold_s`` seconds."""
    term = env.command_manager.get_term(command_name)
    done = (term.time_at_goal >= hold_s) & term.goal_reached
    return torch.as_tensor(done, dtype=torch.bool, device=env.device)
