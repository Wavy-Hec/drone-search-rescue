# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Configuration of the mixed velocity command."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class VelocityModeCfg:
    """One kind of velocity command of :class:`MixedVelocityCommandCfg`, drawn uniformly from its ranges.

    A mode whose three ranges are all (0, 0) stands still: its envs get an exact zero command, like the standing envs
    of Isaac Lab's ``UniformVelocityCommandCfg``.
    """

    weight: float = MISSING
    """Share of the commands drawn in this mode (the weights are normalized over the modes)."""

    lin_vel_x: tuple[float, float] = (0.0, 0.0)
    """Forward velocity range [m/s]."""

    lin_vel_y: tuple[float, float] = (0.0, 0.0)
    """Sideways velocity range [m/s]."""

    ang_vel_z: tuple[float, float] = (0.0, 0.0)
    """Yaw-rate range [rad/s]."""

    yaw_either_way: bool = False
    """Negate the drawn yaw rate half of the time. With a range like (0.4, 1.0) the robot turns left or right, but
    never slowly."""


@configclass
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    """Body-frame velocity command ``(vx, vy, yaw_rate)`` drawn from a weighted mixture of :class:`VelocityModeCfg`.

    At every resampling each env draws a mode by weight and then every component of its command uniformly from that
    mode's ranges. The mixture can follow how a policy is used, e.g. mostly walking forward at moderate speed,
    sometimes turning on the spot or standing still, where a single uniform box spreads the commands evenly over all
    directions and speeds. Yaw rates are drawn directly: :attr:`heading_command` must stay False.

    :attr:`ranges` must contain the ranges of every mode. They are the command ranges of the policy: other tasks read
    them, e.g. the rescue finale clips its path follower's commands to them.
    """

    class_type: type | str = "quadruped_lab.tasks.locomotion.mdp.commands:MixedVelocityCommand"

    modes: dict[str, VelocityModeCfg] = MISSING
    """Command modes by name."""
