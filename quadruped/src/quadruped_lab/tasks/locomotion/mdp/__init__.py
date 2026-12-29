# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Commands, rewards and the curriculum that Isaac Lab's velocity task does not have.

``commands.py`` is only named as a string in its config, so that the configs can be imported before the simulator runs.
"""

from .commands_cfg import MixedVelocityCommandCfg, VelocityModeCfg
from .curriculums import terrain_levels_tracking
from .rewards import StepHeight, hasty_steps, lean_l2, lin_vel_overspeed_l2, stands_still
