# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Settings of the mixed velocity command."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class VelocityModeCfg:
    """One kind of command, drawn uniformly from its ranges. With all ranges at (0, 0) the robot stands still."""

    weight: float = MISSING  # share of the commands, relative to the other modes
    lin_vel_x: tuple[float, float] = (0.0, 0.0)  # forward [m/s]
    lin_vel_y: tuple[float, float] = (0.0, 0.0)  # sideways [m/s]
    ang_vel_z: tuple[float, float] = (0.0, 0.0)  # yaw rate [rad/s]
    yaw_either_way: bool = False  # flip the yaw rate half of the time: (0.4, 1.0) then turns both ways, never slowly


@configclass
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity command ``(vx, vy, yaw_rate)`` in the body frame: a mode drawn by weight, then a draw from its ranges.

    ``ranges`` must contain the ranges of every mode. The rescue finale clips its path follower's commands to them.
    ``heading_command`` must stay False, because the yaw rates are drawn directly.
    """

    class_type: type | str = "quadruped_lab.tasks.locomotion.mdp.commands:MixedVelocityCommand"

    modes: dict[str, VelocityModeCfg] = MISSING
