# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2026 Hector Lugo
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity tracking on flat ground, without a height scan (48 observations)."""

from isaaclab.utils import configclass

from .rough_env_cfg import CustomQuadRoughEnvCfg


@configclass
class CustomQuadFlatEnvCfg(CustomQuadRoughEnvCfg):
    """The rough task on a flat plane."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.25

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None
