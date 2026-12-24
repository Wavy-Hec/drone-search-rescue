# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Rubble-terrain velocity tracking for the custom quadruped: a height-scan policy for the rescue finale, fine-tuned
from the converted 2.x policy.

The policy interface is the rough task's (``rough_env_cfg.py``): the same 235 observations (48 proprioceptive values
and the 187-ray height scan from the trunk) with the same noise and clipping, joint-position actions with scale 0.25
around the default pose, 5 ms physics steps with decimation 4. The rescue finale's task keeps that interface and only
replaces the velocity command by its path follower, so a checkpoint of this task drives the finale as it is.

What changes against the rough task, and why (PORT_NOTES.md, sections 5, 6 and 11, and the rescue finale's README):

* **Robot:** :data:`~quadruped_lab.assets.custom_quad.CUSTOM_QUAD_FEET_CFG`, with sphere feet that touch the ground
  (in ``robot.usd`` the calves carry the robot), spawned 0.5-0.7 m up instead of 0.719 m, and joint speeds bounded by
  the DC motor's torque-speed curve (21 rad/s) instead of the asset's 10 rad/s solver limit.
* **Terrain** like the SAR site of the finale (:data:`RUBBLE_TERRAINS_CFG`): rubble, pyramid slopes and pits whose
  faces rise at up to 28 deg (the site's crater walls reach about 24 deg), boxes and debris blocks up to 0.18 m, and
  fewer and lower stairs. The finale's planner keeps its routes to slopes of at most 23 deg and steps of at most
  0.15 m.
* **Commands** like the path follower's (:data:`RUBBLE_COMMAND_MODES`): mostly 0.3-0.7 m/s forward with yaw rates up
  to 0.9 rad/s and small sideways corrections, turns on the spot at up to 1 rad/s, standing still, some faster walking
  up to 1 m/s and a share of the rough task's omnidirectional commands. Yaw rates are drawn directly (the follower
  commands yaw rates, not headings) and resampled every 4-8 s, on the slope tiles as everywhere else.
* **Rewards** (:class:`CustomQuadRubbleRewardsCfg`): a trunk height of :data:`RUBBLE_BASE_HEIGHT` above the terrain
  against the tall stance on nearly straight legs (the 2.x policy walks with the trunk 0.69 m up, and 94 % of its
  falls are thigh contacts); feet air time on the real feet; calf and hip contacts penalized, since only the feet
  should touch the ground now; a penalty for running faster than commanded (when it turns on descents of 17 deg and
  steeper, the 2.x policy runs away downhill); a termination penalty; and half the torque penalty, which on its own
  favours straight legs.
* **Physics:** Isaac Sim PhysX only, the backend of the finale, with the rough task's execution settings (Isaac Lab's
  actuator path, the 2.3.2 TGS setting), which the finale's task uses as well.
* The height scan refreshes every policy step (``update_period=0``, known issue 6), and the robots get random pushes
  as in Isaac Lab's velocity base.

``isaaclab play`` and ``scripts/eval_policy.py`` apply the velocity base's ``play_mode()``: no observation noise, no
pushes, a 5 x 5 terrain grid without curriculum and random spawn levels.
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

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg, RewardsCfg
from isaaclab_tasks.utils import PresetCfg

from quadruped_lab.assets.custom_quad import CUSTOM_QUAD_FEET_CFG
from quadruped_lab.tasks.locomotion.mdp import (
    MixedVelocityCommandCfg,
    VelocityModeCfg,
    lean_l2,
    lin_vel_overspeed_l2,
    terrain_levels_tracking,
)

from .rough_env_cfg import CustomQuadRoughEnvCfg

MAX_SLOPE = math.tan(math.radians(28.0))
"""Slope of the faces of the slope and pit tiles at the highest difficulty (rise over run; 28 deg). Isaac Lab's pyramid
faces rise at this slope along the tile's centre lines and only get steeper near the corners of the platform, where
two faces meet."""

RUBBLE_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    # every share is a multiple of 1/20, so each sub-terrain fills whole columns of the 20-column curriculum grid
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.05),
        # rubble: bumps of 1-8 cm every 10 cm, and smoother lumps drawn up to 10 cm high every 30 cm
        "rubble": HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.08), noise_step=0.01, border_width=0.25
        ),
        "rubble_coarse": HfRandomUniformTerrainCfg(
            proportion=0.05, noise_range=(0.0, 0.1), noise_step=0.02, downsampled_scale=0.3, border_width=0.25
        ),
        # pyramids and pits like the crater: the robots start on the platform at the top or the bottom
        "slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, MAX_SLOPE), platform_width=2.0, border_width=0.25
        ),
        "pit": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, MAX_SLOPE), platform_width=2.0, border_width=0.25
        ),
        # boxes of +-2..9 cm (neighbours differ by up to 18 cm) and debris blocks of 3-18 cm on flat ground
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
        # stairs of 3-18 cm (the rough task: 5-23 cm, on 40 % of the tiles)
        "stairs": MeshPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.18), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
        "stairs_inv": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.03, 0.18), step_width=0.35, platform_width=3.0, border_width=1.0
        ),
    },
)
"""Training terrain of the rubble task: 10 difficulty rows x 20 columns of 8 m tiles, like Isaac Lab's rough terrain."""

RUBBLE_COMMAND_MODES = {
    "stand": VelocityModeCfg(weight=0.10),
    "turn": VelocityModeCfg(weight=0.15, ang_vel_z=(0.4, 1.0), yaw_either_way=True),
    "walk": VelocityModeCfg(weight=0.55, lin_vel_x=(0.3, 0.7), lin_vel_y=(-0.25, 0.25), ang_vel_z=(-0.9, 0.9)),
    "fast": VelocityModeCfg(weight=0.10, lin_vel_x=(0.7, 1.0), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.5, 0.5)),
    "omni": VelocityModeCfg(weight=0.10, lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)),
}
"""Velocity commands of the rubble task, after the rescue finale's path follower (``drone_lab/teaming/follower.py``):
it drives at 0.3-0.7 m/s with the yaw rate of its pure-pursuit arc (limited to 0.9 rad/s) and a sideways correction of
at most 0.25 m/s, turns on the spot at 1.2 rad/s per rad of heading error (clipped to 1 rad/s, ended below 0.5 rad,
so at least 0.6 rad/s), and stands still at the goal. ``fast`` and ``omni`` (the rough task's command box) keep the
policy general."""

RUBBLE_BASE_HEIGHT = 0.55
"""Trunk height target above the terrain [m]: legs bent about halfway between the default pose (0.455 m on the sphere
feet) and the 2.x policy's tall stance (0.69 m), with thighs and calves about 40 deg from vertical."""


@configclass
class RubblePhysicsCfg(PresetCfg):
    """Isaac Sim PhysX is the only physics preset of the rubble task (``physx`` is an alias of it).

    The rescue finale walks on Isaac Sim PhysX, and ``robot_feet.usd`` keeps the collision layout of ``robot.usd``,
    which Newton cannot import. The settings are the rough task's: the velocity base's PhysX preset with the 2.3.2 TGS
    setting.
    """

    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15, enable_external_forces_every_iteration=False)
    physx = isaacsim_physx
    default = isaacsim_physx


@configclass
class CustomQuadRubbleRewardsCfg(RewardsCfg):
    """The velocity task's rewards plus the trunk height, an overspeed penalty, a termination penalty and a bonus for
    staying up.

    Without the bonus, a robot that had not learned to walk paid more in penalties per second (vertical speed, calf
    contacts, torques) than the tracking terms gave it, so falling at once was its best option: trained from scratch,
    the episodes shrank from 59 to 13 policy steps over the first 108 iterations, every one ending in a fall. One
    point per second alive outweighs those penalties, so staying up always pays; the trunk-height term keeps the
    robot from collecting it in a crouch.
    """

    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-20.0,
        params={"target_height": RUBBLE_BASE_HEIGHT, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    lin_vel_overspeed_l2 = RewTerm(
        func=lin_vel_overspeed_l2, weight=-2.0, params={"command_name": "base_velocity", "margin": 0.2}
    )
    # Without it the policy walked with the trunk 10 to 30 degrees to one side, and a laser on its back looked at the
    # ground there. Measured against the ground, not against gravity: it may follow a slope.
    lean_l2 = RewTerm(func=lean_l2, weight=-5.0, params={"sensor_cfg": SceneEntityCfg("height_scanner")})
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)


@configclass
class CustomQuadRubbleEnvCfg(CustomQuadRoughEnvCfg):
    """Custom quadruped with sphere feet on rubble, slopes and steps, with path-follower-like commands."""

    rewards: CustomQuadRubbleRewardsCfg = CustomQuadRubbleRewardsCfg()

    def __post_init__(self) -> None:
        """Apply the rubble task's robot, terrain, commands, rewards and physics on top of the rough task."""
        super().__post_init__()

        # physics: Isaac Sim PhysX only, Isaac Lab's actuator path (fresh joint positions in the DC-motor PD)
        self.sim.physics = RubblePhysicsCfg()
        self.sim.use_newton_actuators = False

        # scene: sphere feet; terrain like the SAR site; height scan refreshed on every read (once per policy step)
        self.scene.robot = replace(CUSTOM_QUAD_FEET_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = replace(RUBBLE_TERRAINS_CFG, curriculum=True)
        # the terrain level follows how the episode went (a time-out while tracking: up; a fall: down), not how far
        # the robot got from its start, which commands that turn and stand on the spot do not reward
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_tracking)
        self.scene.height_scanner.update_period = 0.0

        # commands like the path follower's; the command box (the policy's command ranges) stays the rough task's
        self.commands.base_velocity = MixedVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 8.0),
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
            ),
            modes=RUBBLE_COMMAND_MODES,
        )

        # events: spawn 0.5-0.7 m up, which covers the landing from the rescue finale's respawn height (0.65 m), and
        # the velocity base's random pushes
        self.events.reset_base.params["pose_range"]["z"] = (0.0, 0.2)
        self.events.push_robot = EventsCfg().push_robot

        # rewards: real feet in the air, no calf or hip on the ground, softer torque penalty, and twice the rough task's
        # tracking weights: with those alone the new penalties were bought with tracking (0.20 m/s off on this task
        # against the 2.x policy's 0.14), and in the rescue finale the robots drifted off their routes into objects
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5
        self.rewards.feet_air_time.weight = 0.125
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_calf", ".*_hip"]), "threshold": 1.0},
        )
        self.rewards.dof_torques_l2.weight = -1.0e-4
