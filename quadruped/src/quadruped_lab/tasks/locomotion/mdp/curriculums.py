# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Curriculum terms of the locomotion tasks."""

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
    """Terrain curriculum for commands that turn and stand on the spot: a robot that lasted its whole episode while
    following the command moves to harder terrain, and one that fell moves to easier terrain.

    Isaac Lab's ``terrain_levels_vel`` promotes a robot that ends more than half a tile from where it started and
    demotes one that covered less than half of its commanded distance, which assumes straight, heading-controlled
    commands. With commands that turn at up to 0.9 rad/s, stop and change every 4-8 s, a robot that follows them well
    often ends near its start: an ideal tracker of the rubble task's commands would be promoted after 47 % of its
    episodes and demoted after 37 %, and a robot that stands still on a "stand" or "turn" draw could never be demoted.
    Here the episode's own outcome decides: a time-out with mean tracking errors below ``max_error_xy`` [m/s] and
    ``max_error_yaw`` [rad/s] moves up, a fall moves down, anything else stays.

    The errors come from the command term's running sums (:meth:`MixedVelocityCommand.episode_tracking_errors
    <quadruped_lab.tasks.locomotion.mdp.commands.MixedVelocityCommand.episode_tracking_errors>`), since the curriculum
    runs before the command term finishes the episode. Only works with the terrain type ``generator``.

    Returns:
        The mean terrain level of all envs.
    """
    terrain = env.scene.terrain
    error_xy, error_yaw = env.command_manager.get_term(command_name).episode_tracking_errors(env_ids)
    survived = env.termination_manager.time_outs[env_ids]
    fell = env.termination_manager.terminated[env_ids]
    move_up = survived & (error_xy < max_error_xy) & (error_yaw < max_error_yaw)
    move_down = fell & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
