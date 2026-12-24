# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2026 Hector Lugo
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity tracking on rough terrain with a height scan (235 observations, 12 actions).

The checkpoint in ``checkpoints_2x/`` was trained in Isaac Lab 2.x. The settings marked "as in 2.x" keep its behaviour.
"""

from isaaclab.utils import configclass, replace
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.utils import PresetCfg

from quadruped_lab.assets.custom_quad import CUSTOM_QUAD_CFG, CUSTOM_QUAD_NEWTON_CFG


@configclass
class CustomQuadRobotCfg(PresetCfg):
    """The robot for the physics engine chosen with ``physics=`` on the command line."""

    default = replace(CUSTOM_QUAD_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    newton_mjwarp = replace(CUSTOM_QUAD_NEWTON_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    newton_kamino = newton_mjwarp


@configclass
class UseNewtonActuatorsCfg(PresetCfg):
    """Whether the engine computes the motors itself (native actuators) or Isaac Lab does.

    On Isaac Sim PhysX the native path uses joint positions that are one to three physics steps old, and the policy
    then tracks its commands worse.
    """

    default: bool = False
    ovphysx: bool = True
    newton_mjwarp: bool = True
    newton_kamino: bool = True


@configclass
class CustomQuadRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Isaac Lab's rough velocity task with the custom quadruped."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # Isaac Lab 3.0 defaults to Newton here
        physics = self.sim.physics
        physics.isaacsim_physx.enable_external_forces_every_iteration = False  # as in 2.x
        physics.default = physics.isaacsim_physx
        # "physx" would pick OvPhysX without a window and Isaac Sim PhysX with one: the same command, two engines
        physics.physx = physics.isaacsim_physx
        self.sim.use_newton_actuators = UseNewtonActuatorsCfg()

        self.scene.robot = CustomQuadRobotCfg()
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/trunk"
        # lower obstacles, because the robot is small
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        sub_terrains["random_rough"].noise_step = 0.01

        self.actions.joint_pos.scale = 0.25

        self.events.push_robot = None
        # as in 2.x: add -1 to 3 kg. The 3.0 default multiplies the mass and fails with a negative bound.
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.add_base_mass.params["operation"] = "add"
        self.events.add_base_mass.params["distribution"] = "uniform"
        self.events.add_base_mass.params["asset_cfg"].body_names = "trunk"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "trunk"
        self.events.base_com.params["asset_cfg"].body_names = "trunk"
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), (0.0, 0.0)),
        }

        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.weight = 0.01
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_acc_l2.weight = -2.5e-7

        self.terminations.base_contact.params["sensor_cfg"].body_names = ["trunk", ".*_thigh"]
