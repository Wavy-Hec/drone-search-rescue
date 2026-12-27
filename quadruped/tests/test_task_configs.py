# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The rough, flat and depth tasks: physics settings, robot files, and the interface of the trained policy."""

import math
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("isaaclab_tasks")
torch = pytest.importorskip("torch")

ROUGH = "Isaac-Velocity-Rough-Custom-Quad-v0"
FLAT = "Isaac-Velocity-Flat-Custom-Quad-v0"
DEPTH = "Isaac-Velocity-Rough-Depth-Custom-Quad-v0"
TASKS = [FLAT, ROUGH, DEPTH]
PHYSX_SELECTIONS = ([], ["physics=isaacsim_physx"], ["physics=physx"])
NEWTON_SELECTIONS = (["physics=newton_mjwarp"], ["physics=newton_kamino"])
# the observations the released policy was trained with: 48 + 187 = 235 values
POLICY_LAYOUT = [
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("joint_pos", 12),
    ("joint_vel", 12),
    ("actions", 12),
    ("height_scan", 187),
]


@pytest.mark.parametrize("task_id", TASKS)
def test_physics_defaults_to_isaacsim_physx(task_id: str, resolve: Callable[..., tuple]) -> None:
    """Isaac Lab's own velocity task defaults to Newton. ``physx`` always means Isaac Sim PhysX here."""
    for overrides in PHYSX_SELECTIONS:
        env_cfg, _ = resolve(task_id, overrides)
        assert type(env_cfg.sim.physics).__name__ == "PhysxCfg", overrides
    env_cfg, _ = resolve(task_id, ["physics=newton_mjwarp"])
    assert type(env_cfg.sim.physics).__name__ == "NewtonCfg"


@pytest.mark.parametrize("task_id", TASKS)
def test_execution_settings_per_backend(task_id: str, resolve: Callable[..., tuple]) -> None:
    """Isaac Sim PhysX runs as in Isaac Lab 2.x, Newton and OvPhysX with the defaults of 3.0."""
    from isaaclab.sim import SimulationCfg
    from isaaclab_ov.physics import OvPhysxCfg

    native_default = SimulationCfg().use_newton_actuators
    assert native_default is True
    for play_mode in (False, True):
        for overrides in PHYSX_SELECTIONS:
            env_cfg, _ = resolve(task_id, overrides, play_mode=play_mode)
            assert env_cfg.sim.use_newton_actuators is False, overrides
            assert env_cfg.sim.physics.enable_external_forces_every_iteration is False, overrides
        for overrides in NEWTON_SELECTIONS:
            env_cfg, _ = resolve(task_id, overrides, play_mode=play_mode)
            assert env_cfg.sim.use_newton_actuators is native_default, overrides
        env_cfg, _ = resolve(task_id, ["physics=ovphysx"], play_mode=play_mode)
        assert env_cfg.sim.use_newton_actuators is native_default
        assert (
            env_cfg.sim.physics.enable_external_forces_every_iteration
            is OvPhysxCfg().enable_external_forces_every_iteration
        )


@pytest.mark.parametrize("task_id", TASKS)
def test_newer_defaults_can_be_chosen(task_id: str, resolve: Callable[..., tuple]) -> None:
    """Two overrides on the command line bring the defaults of Isaac Lab 3.0 back."""
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    overrides = ["env.sim.use_newton_actuators=true", "env.sim.physics.enable_external_forces_every_iteration=true"]
    env_cfg, _ = resolve(task_id, ["physics=isaacsim_physx", *overrides])
    assert env_cfg.sim.use_newton_actuators is SimulationCfg().use_newton_actuators is True
    assert (
        env_cfg.sim.physics.enable_external_forces_every_iteration
        is PhysxCfg().enable_external_forces_every_iteration
        is True
    )
    # and the other way round for Newton
    env_cfg, _ = resolve(task_id, ["physics=newton_mjwarp", "env.sim.use_newton_actuators=false"])
    assert env_cfg.sim.use_newton_actuators is False


@pytest.mark.parametrize("task_id", TASKS)
def test_play_mode(task_id: str, resolve: Callable[..., tuple]) -> None:
    """Few envs, a small terrain, no noise and no pushes."""
    env_cfg, _ = resolve(task_id, ["physics=isaacsim_physx"], play_mode=True)
    assert env_cfg.scene.num_envs <= 50
    assert env_cfg.events.push_robot is None and env_cfg.events.base_external_force_torque is None
    for group in env_cfg.observations.__dataclass_fields__:
        assert getattr(env_cfg.observations, group).enable_corruption is False
    generator = env_cfg.scene.terrain.terrain_generator
    if generator is not None:
        assert (generator.num_rows, generator.num_cols, generator.curriculum) == (5, 5, False)
        assert env_cfg.scene.terrain.max_init_terrain_level is None


def test_rough_policy_layout_matches_checkpoint(
    require_file: Callable[[Path], Path], resolve: Callable[..., tuple]
) -> None:
    """The observations have the order and sizes the policy expects."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    from isaaclab.managers import ObservationTermCfg
    from isaaclab.sensors.ray_caster.patterns import grid_pattern

    env_cfg, agent_cfg = resolve(ROUGH)
    group = env_cfg.observations.policy
    names = [n for n in group.__dataclass_fields__ if isinstance(getattr(group, n), ObservationTermCfg)]
    assert names == [name for name, _ in POLICY_LAYOUT]
    assert group.concatenate_terms and group.enable_corruption
    assert group.height_scan.clip == (-1.0, 1.0)
    assert (group.joint_vel.noise.n_min, group.joint_vel.noise.n_max) == (-1.5, 1.5)
    assert all(getattr(group, n).scale is None for n in names)
    rays = grid_pattern(env_cfg.scene.height_scanner.pattern_cfg, "cpu")[0].shape[0]
    stage = Usd.Stage.Open(str(require_file(Path(env_cfg.scene.robot.spawn.usd_path))))
    dofs = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert rays == 187 and len(dofs) == 12
    assert sum(size for _, size in POLICY_LAYOUT) == 235
    assert agent_cfg.obs_groups == {"actor": ["policy"], "critic": ["policy"]}
    assert env_cfg.actions.joint_pos.scale == 0.25
    assert (env_cfg.sim.dt, env_cfg.decimation) == (0.005, 4)


def test_mass_event_and_motor(resolve: Callable[..., tuple]) -> None:
    """The added mass and the motor are those of the first training."""
    env_cfg, _ = resolve(ROUGH)
    mass = env_cfg.events.add_base_mass.params
    assert (mass["mass_distribution_params"], mass["operation"], mass["distribution"]) == (
        (-1.0, 3.0),
        "add",
        "uniform",
    )
    motor = env_cfg.scene.robot.actuators["base_legs"]
    assert (motor.actuator_effort_limit, motor.joint_effort_limit, motor.saturation_effort) == (45.0, 45.0, 45.0)
    assert (motor.actuator_velocity_limit, motor.stiffness, motor.damping) == (21.0, 60.0, 1.5)
    assert Path(env_cfg.scene.robot.spawn.usd_path).is_file()
    assert env_cfg.scene.robot.joint_ordering is None


@pytest.mark.parametrize("task_id", TASKS)
def test_robot_preset_per_backend(task_id: str, resolve: Callable[..., tuple]) -> None:
    """Newton gets its own robot file, with joints and bodies in the order of PhysX."""
    from quadruped_lab.assets.custom_quad import (
        CUSTOM_QUAD_CFG,
        CUSTOM_QUAD_FEET_USD_PATH,
        CUSTOM_QUAD_NEWTON_USD_PATH,
        CUSTOM_QUAD_PHYSX_BODY_ORDER,
        CUSTOM_QUAD_PHYSX_JOINT_ORDER,
        CUSTOM_QUAD_USD_PATH,
    )

    for overrides in PHYSX_SELECTIONS:
        robot = resolve(task_id, overrides)[0].scene.robot
        assert robot.spawn.usd_path == str(CUSTOM_QUAD_USD_PATH), overrides
        assert robot.joint_ordering is None and robot.body_ordering is None, overrides
    for overrides in NEWTON_SELECTIONS:
        robot = resolve(task_id, overrides)[0].scene.robot
        assert robot.spawn.usd_path == str(CUSTOM_QUAD_NEWTON_USD_PATH), overrides
        assert robot.joint_ordering == list(CUSTOM_QUAD_PHYSX_JOINT_ORDER)
        assert robot.body_ordering == list(CUSTOM_QUAD_PHYSX_BODY_ORDER)
        assert robot.prim_path == "{ENV_REGEX_NS}/Robot"
        assert robot.actuators == CUSTOM_QUAD_CFG.actuators and robot.init_state == CUSTOM_QUAD_CFG.init_state
    # another file on the command line wins
    other = str(CUSTOM_QUAD_FEET_USD_PATH)
    robot = resolve(task_id, ["physics=newton_mjwarp", f"env.scene.robot.spawn.usd_path={other}"])[0].scene.robot
    assert robot.spawn.usd_path == other


def test_depth_task_layout(resolve: Callable[..., tuple]) -> None:
    """Camera, renderer, and what the actor and the critic get to see."""
    from isaaclab.utils.math import quat_apply
    from isaaclab_tasks.core.velocity import mdp

    env_cfg, agent_cfg = resolve(DEPTH, ["physics=isaacsim_physx"])
    camera = env_cfg.scene.depth_camera
    assert camera.offset.rot == (0.24184, -0.24184, -0.66446, 0.66446) and camera.offset.convention == "opengl"
    assert camera.offset.pos == (0.47, 0.0, 0.08)
    # an OpenGL camera looks along -z
    forward = quat_apply(torch.tensor([camera.offset.rot]), torch.tensor([[0.0, 0.0, -1.0]]))[0]
    assert math.degrees(math.asin(-forward[2].item())) == pytest.approx(50.0, abs=0.1) and forward[0] > 0
    assert camera.update_period == 0.0 and env_cfg.scene.lazy_sensor_update
    assert type(camera.renderer_cfg).__name__ == "NewtonWarpRendererCfg"
    term = env_cfg.observations.depth.depth_image
    assert term.func.__name__ == "body_mounted_image_depth" and issubclass(term.func, mdp.image_depth)
    assert term.params["asset_cfg"].name == "robot" and term.params["asset_cfg"].body_names == "trunk"
    assert camera.prim_path.split("/")[-2] == term.params["asset_cfg"].body_names and camera.update_latest_camera_pose
    assert term.params["channel_first"] and term.params["data_type"] == "distance_to_camera"
    assert term.params["max_depth"] == camera.spawn.clipping_range[1]
    assert env_cfg.observations.policy.height_scan is None
    assert agent_cfg.obs_groups == {"actor": ["policy", "depth"], "critic": ["policy", "privileged"]}
    assert type(agent_cfg.actor).__name__ == "RslRlCNNModelCfg"
    rtx_cfg, _ = resolve(DEPTH, ["physics=isaacsim_physx", "renderer=isaacsim_rtx"])
    assert type(rtx_cfg.scene.depth_camera.renderer_cfg).__name__ == "IsaacRtxRendererCfg"


def test_depth_task_has_its_own_learning_rate(resolve: Callable[..., tuple]) -> None:
    """Fixed learning rate and 8 mini-batches, the rest as in the rough and flat tasks."""
    _, rough = resolve(ROUGH)
    _, flat = resolve(FLAT)
    _, depth = resolve(DEPTH)
    for agent in (rough, flat):
        algo = agent.algorithm
        assert (algo.schedule, algo.learning_rate, algo.num_mini_batches) == ("adaptive", 1.0e-3, 4)
    algo = depth.algorithm
    assert (algo.schedule, algo.learning_rate, algo.num_mini_batches) == ("fixed", 7.0e-5, 8)
    for field in ("value_loss_coef", "entropy_coef", "clip_param", "num_learning_epochs", "gamma", "lam", "desired_kl"):
        assert getattr(algo, field) == getattr(rough.algorithm, field), field
    assert depth.check_for_nan
    _, overridden = resolve(DEPTH, ["agent.check_for_nan=false"])
    assert overridden.check_for_nan is False


def test_depth_actor_takes_the_image(resolve: Callable[..., tuple]) -> None:
    """The CNN fits the size of the camera image."""
    pytest.importorskip("rsl_rl")
    from rsl_rl.models import CNNModel
    from tensordict import TensorDict

    from isaaclab.utils import to_dict
    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    env_cfg, agent_cfg = resolve(DEPTH)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    cam = env_cfg.scene.depth_camera
    obs = TensorDict(
        {
            "policy": torch.zeros(2, 48),
            "depth": torch.zeros(2, 1, cam.height, cam.width),
            "privileged": torch.zeros(2, 187),
        },
        batch_size=[2],
    )
    actor_cfg = to_dict(agent_cfg.actor)
    actor_cfg.pop("class_name")
    actor = CNNModel(obs, agent_cfg.obs_groups, "actor", 12, **actor_cfg)
    assert actor(obs).shape == (2, 12)
    assert actor.cnn_latent_dim == 768
