# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Curriculum of the rubble task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_tracking(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    max_error_xy: float = 0.35,
    max_error_yaw: float = 0.5,
) -> torch.Tensor:
    """Harder terrain after an episode without a fall and with small tracking errors, easier terrain after a fall.

    Isaac Lab's ``terrain_levels_vel`` goes by the distance from the start, which assumes long straight walks. These
    commands turn and stop, so a robot that follows them perfectly often ends near its start: it would move up after
    47 % of its episodes and down after 37 %. The errors are in m/s and rad/s. Returns the mean terrain level.
    """
    terrain = env.scene.terrain
    error_xy, error_yaw = env.command_manager.get_term(command_name).episode_tracking_errors(env_ids)
    survived = env.termination_manager.time_outs[env_ids]
    fell = env.termination_manager.terminated[env_ids]
    move_up = survived & (error_xy < max_error_xy) & (error_yaw < max_error_yaw)
    move_down = fell & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
