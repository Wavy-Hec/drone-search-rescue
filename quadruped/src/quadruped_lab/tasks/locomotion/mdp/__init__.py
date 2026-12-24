# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""MDP terms of the locomotion tasks beyond those of Isaac Lab's velocity task.

The command implementation (:mod:`.commands`) is referenced lazily by its config's ``class_type`` string, so importing
this package (and the env configs) stays cheap and works before the simulator is launched. The task registration
skips this package (``import_packages`` in :mod:`quadruped_lab.tasks` blacklists ``.mdp``).
"""

from .commands_cfg import MixedVelocityCommandCfg, VelocityModeCfg
from .curriculums import terrain_levels_tracking
from .rewards import lean_l2, lin_vel_overspeed_l2
