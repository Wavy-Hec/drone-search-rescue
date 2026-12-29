# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2026 Hector Lugo
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The custom 12-joint quadruped: one configuration for each version of its USD file.

``robot.usd`` is the robot the first policies were trained on. ``robot_newton.usd`` and ``robot_feet.usd`` are small
layers on top of it with other colliders, written by ``scripts/make_newton_asset.py`` and ``make_feet_asset.py``.
"""

from math import pi

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.utils import replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from . import QUADRUPED_LAB_ASSETS_DIR

CUSTOM_QUAD_USD_DIR = QUADRUPED_LAB_ASSETS_DIR / "robots" / "custom_quad"
CUSTOM_QUAD_USD_PATH = CUSTOM_QUAD_USD_DIR / "robot.usd"
CUSTOM_QUAD_NEWTON_USD_PATH = CUSTOM_QUAD_USD_DIR / "robot_newton.usd"
CUSTOM_QUAD_FEET_USD_PATH = CUSTOM_QUAD_USD_DIR / "robot_feet.usd"

# Isaac Sim PhysX lists joints and bodies breadth-first, and the policies expect that order. Newton lists them per leg.
_LEGS = ("FL", "FR", "RL", "RR")
CUSTOM_QUAD_PHYSX_JOINT_ORDER = tuple(f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in _LEGS)
CUSTOM_QUAD_PHYSX_BODY_ORDER = (
    "trunk",
    *(f"{leg}_{part}" for part in ("hip", "thigh", "calf", "foot") for leg in _LEGS),
)

CUSTOM_QUAD_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(CUSTOM_QUAD_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=[
            UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
        ],
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.719),  # height with straight legs, as in the first training: the robot drops at every reset
        joint_pos={
            ".*L_hip_joint": pi / 45,
            ".*R_hip_joint": pi / 45,
            "F[L,R]_thigh_joint": -5 * pi / 18,
            "R[L,R]_thigh_joint": -5 * pi / 18,
            ".*_calf_joint": 5 * pi / 9,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,  # only for rewards and terminations, the simulation uses the full range
    actuators={
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            actuator_effort_limit=45.0,  # [N m]
            joint_effort_limit=45.0,
            saturation_effort=45.0,
            actuator_velocity_limit=21.0,  # [rad/s], where the motor's torque-speed curve reaches zero
            stiffness=60.0,
            damping=1.5,
            friction=0.0,
        ),
    },
)

# Newton only builds colliders from meshes and shapes. robot.usd has the collision settings one level above its meshes,
# so Newton would find none of its 17 colliders.
CUSTOM_QUAD_NEWTON_CFG = replace(
    CUSTOM_QUAD_CFG,
    spawn=replace(CUSTOM_QUAD_CFG.spawn, usd_path=str(CUSTOM_QUAD_NEWTON_USD_PATH)),
    joint_ordering=list(CUSTOM_QUAD_PHYSX_JOINT_ORDER),
    body_ordering=list(CUSTOM_QUAD_PHYSX_BODY_ORDER),
)

# In robot.usd the feet lie inside the tips of the calves and never touch the ground. Here they are spheres of 4.5 cm
# radius that stick out, and there is no friction in the joints, see scripts/make_feet_asset.py. The file keeps the
# other colliders of robot.usd, so it only works on PhysX.
CUSTOM_QUAD_FEET_CFG = replace(
    CUSTOM_QUAD_CFG,
    spawn=replace(CUSTOM_QUAD_CFG.spawn, usd_path=str(CUSTOM_QUAD_FEET_USD_PATH)),
    init_state=replace(CUSTOM_QUAD_CFG.init_state, pos=(0.0, 0.0, 0.5)),  # it stands at 0.46 m
    # the USD file limits the joints to 10 rad/s, which would stop them before the motor does
    actuators={"base_legs": replace(CUSTOM_QUAD_CFG.actuators["base_legs"], joint_velocity_limit=21.0)},
)
