# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Velocity tracking on rubble, slopes and steps: the task of the policy that walks to the people the drone found.

Observations and actions are those of the rough task, so training can start from its checkpoint. The rescue in ``sim/``
starts from this task too: the same robot, observations and actions, but with its own terrain, start, commands and
endings, and without noise and pushes.
"""

import math

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)
from isaaclab.terrains.trimesh import (
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    MeshRandomGridTerrainCfg,
)
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.contrib.velocity.config.spot.mdp import GaitReward
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg, RewardsCfg
from isaaclab_tasks.utils import PresetCfg

from quadruped_lab.assets.custom_quad import CUSTOM_QUAD_FEET_CFG
from quadruped_lab.tasks.locomotion.mdp import (
    MixedVelocityCommandCfg,
    StepHeight,
    VelocityModeCfg,
    hasty_steps,
    lean_l2,
    lin_vel_overspeed_l2,
    stands_still,
    terrain_levels_tracking,
)

from .rough_env_cfg import CustomQuadRoughEnvCfg

MAX_SLOPE = math.tan(math.radians(28.0))  # the steepest slopes of the search site, its crater walls, have about 24 deg
RUBBLE_BASE_HEIGHT = 0.55  # wanted trunk height [m], between the default pose (0.46) and nearly straight legs (0.69)
STEP_TIME = 0.28  # the feet should stay at least so long in the air, and on the ground [s]
STEP_HEIGHT = 0.09  # wanted height of a step [m]


def _feet(sensor: str) -> SceneEntityCfg:
    return SceneEntityCfg(sensor, body_names=".*_foot")


# 10 rows of rising difficulty, 20 columns. Every proportion is a multiple of 1/20, so each terrain fills whole columns.
RUBBLE_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.05),
        "rubble": HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.08), noise_step=0.01, border_width=0.25
        ),
        "rubble_coarse": HfRandomUniformTerrainCfg(
            proportion=0.05, noise_range=(0.0, 0.1), noise_step=0.02, downsampled_scale=0.3, border_width=0.25
        ),
        "slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, MAX_SLOPE), platform_width=2.0, border_width=0.25
        ),
        "pit": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, MAX_SLOPE), platform_width=2.0, border_width=0.25
        ),
        # each box goes up or down by at most 9 cm, so two neighbours differ by up to 18 cm
        "boxes": MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.45, grid_height_range=(0.02, 0.09), platform_width=2.0
        ),
        "debris": HfDiscreteObstaclesTerrainCfg(
            proportion=0.15,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.3, 1.2),
            obstacle_height_range=(0.03, 0.18),
            num_obstacles=30,
            platform_width=2.0,
            border_width=0.25,
        ),
        "stairs": MeshPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.18), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
        "stairs_inv": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.18), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
    },
)

# Mostly what the path follower of the rescue commands: 0.3 to 0.7 m/s with up to 0.9 rad/s on arcs, turns on the spot
# at 0.6 to 1 rad/s, and standing at the goal. "fast" and "omni" keep the policy general.
RUBBLE_COMMAND_MODES = {
    "stand": VelocityModeCfg(weight=0.10),
    "turn": VelocityModeCfg(weight=0.15, ang_vel_z=(0.4, 1.0), yaw_either_way=True),
    "walk": VelocityModeCfg(weight=0.55, lin_vel_x=(0.3, 0.7), lin_vel_y=(-0.25, 0.25), ang_vel_z=(-0.9, 0.9)),
    "fast": VelocityModeCfg(weight=0.10, lin_vel_x=(0.7, 1.0), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.5, 0.5)),
    "omni": VelocityModeCfg(weight=0.10, lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)),
}


@configclass
class RubblePhysicsCfg(PresetCfg):
    """Only Isaac Sim PhysX: Newton cannot read the colliders of ``robot_feet.usd``."""

    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15, enable_external_forces_every_iteration=False)
    physx = isaacsim_physx
    default = isaacsim_physx


@configclass
class CustomQuadRubbleRewardsCfg(RewardsCfg):
    """The velocity task's rewards and what the rubble needs in addition."""

    # Without it an untrained robot loses more by the penalties than it wins by tracking, and learns to fall at once.
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    # the policy of the rough task walks on nearly straight legs, and most of its falls are thigh contacts
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-40.0,
        params={"target_height": RUBBLE_BASE_HEIGHT, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    # the policy of the rough task runs away downhill
    lin_vel_overspeed_l2 = RewTerm(
        func=lin_vel_overspeed_l2, weight=-2.0, params={"command_name": "base_velocity", "margin": 0.2}
    )
    # Without it the policy walked with the trunk 10 to 30 degrees to one side, and a laser on its back looked at the
    # ground there. Measured against the ground, not against gravity: it may follow a slope.
    lean_l2 = RewTerm(func=lean_l2, weight=-10.0, params={"sensor_cfg": SceneEntityCfg("height_scanner")})
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)

    # How it walks. Without these four it shuffled along with 5 steps a second, each 1 cm high.
    # The feet on a diagonal move together, and the two pairs take turns.
    trot = RewTerm(
        func=GaitReward,
        weight=4.0,
        params={
            "synced_feet_pair_names": (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")),
            "std": 0.06,
            "max_err": 0.2,
            "velocity_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )
    hasty_steps = RewTerm(
        func=hasty_steps,
        weight=-10.0,
        params={"command_name": "base_velocity", "sensor_cfg": _feet("contact_forces"), "shortest": STEP_TIME},
    )
    step_height = RewTerm(
        func=StepHeight,
        weight=-6.0,
        params={
            "command_name": "base_velocity",
            "target": STEP_HEIGHT,
            "sensor_cfg": _feet("contact_forces"),
            "asset_cfg": _feet("robot"),
        },
    )
    stands_still = RewTerm(
        func=stands_still, weight=4.0, params={"command_name": "base_velocity", "sensor_cfg": _feet("contact_forces")}
    )


@configclass
class CustomQuadRubbleEnvCfg(CustomQuadRoughEnvCfg):
    """The rough task with sphere feet, rubble terrain and the commands of a path follower."""

    rewards: CustomQuadRubbleRewardsCfg = CustomQuadRubbleRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()

        self.sim.physics = RubblePhysicsCfg()
        self.sim.use_newton_actuators = False

        self.scene.robot = replace(CUSTOM_QUAD_FEET_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = replace(RUBBLE_TERRAINS_CFG, curriculum=True)
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_tracking)
        self.scene.height_scanner.update_period = 0.0  # a new scan in every policy step

        self.commands.base_velocity = MixedVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 8.0),
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
            ),
            modes=RUBBLE_COMMAND_MODES,
        )

        # start up to 0.2 m higher, because the rescue drops the robot from 0.65 m
        self.events.reset_base.params["pose_range"]["z"] = (0.0, 0.2)
        self.events.push_robot = EventsCfg().push_robot  # the rough task switched it off

        # twice the tracking weights of the rough task, with which the robots drifted off their routes into objects
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5
        self.rewards.feet_air_time = None  # it wants 0.5 s in the air, so every normal step costs
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_calf", ".*_hip"]), "threshold": 1.0},
        )
        self.rewards.dof_torques_l2.weight = -1.0e-4  # half: the torque penalty favours straight legs
