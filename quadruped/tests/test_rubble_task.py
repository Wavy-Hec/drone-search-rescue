# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The rubble task: config for training and play, the rough task's policy interface, terrain, commands and rewards.

Configs are resolved like ``isaaclab train`` / ``play`` resolve them, on the CPU, without launching Isaac Sim. The
command term and the overspeed penalty run on stand-in envs that hold only what they read.
"""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab_tasks", reason="needs Isaac Lab 3.0")
torch = pytest.importorskip("torch")

import quadruped_lab.tasks  # noqa: F401  (registers the project tasks)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

RUBBLE = "Isaac-Velocity-Rubble-Custom-Quad-v0"
ROUGH = "Isaac-Velocity-Rough-Custom-Quad-v0"


def _resolve(task_id: str, overrides: list[str] | tuple[str, ...] = (), play_mode: bool = False) -> tuple:
    """``(env_cfg, agent_cfg)`` of a task as the ``isaaclab`` CLI resolves it."""
    from isaaclab_tasks.utils.hydra import resolve_task_config

    return resolve_task_config(task_id, "rsl_rl_cfg_entry_point", play_mode=play_mode, overrides=list(overrides))


def _stub_env(num_envs: int, lin_vel_b: torch.Tensor | None = None, command: torch.Tensor | None = None) -> object:
    """Stand-in env with what the command term and the reward terms below read."""
    zeros = torch.zeros(num_envs, 3)
    data = SimpleNamespace(
        root_lin_vel_b=SimpleNamespace(torch=zeros if lin_vel_b is None else lin_vel_b),
        root_ang_vel_b=SimpleNamespace(torch=zeros),
    )
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": SimpleNamespace(data=data)},
        extras={},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None)),
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


def test_terrain_curriculum_follows_the_episode() -> None:
    """A time-out while tracking moves up, a fall moves down, a time-out with poor tracking stays."""
    from quadruped_lab.tasks.locomotion.mdp import terrain_levels_tracking

    moves = {}

    def update_env_origins(env_ids: list[int], move_up: torch.Tensor, move_down: torch.Tensor) -> None:
        moves.update(ids=list(env_ids), up=move_up.tolist(), down=move_down.tolist())

    errors = (torch.tensor([0.1, 0.1, 0.6, 0.1]), torch.tensor([0.1, 0.1, 0.1, 0.9]))
    command = SimpleNamespace(episode_tracking_errors=lambda env_ids: errors)
    env = SimpleNamespace(
        scene=SimpleNamespace(
            terrain=SimpleNamespace(update_env_origins=update_env_origins, terrain_levels=torch.tensor([2, 3, 4, 5]))
        ),
        command_manager=SimpleNamespace(get_term=lambda name: command),
        termination_manager=SimpleNamespace(
            time_outs=torch.tensor([True, False, True, True]), terminated=torch.tensor([False, True, False, False])
        ),
    )
    level = terrain_levels_tracking(env, [0, 1, 2, 3])
    assert moves == {"ids": [0, 1, 2, 3], "up": [True, False, False, False], "down": [False, True, False, False]}
    assert float(level) == 3.5


def test_rubble_task_resolves_for_training_and_play() -> None:
    """Isaac Sim PhysX only, sphere-feet robot, curriculum terrain in training; the velocity base's play mode."""
    from quadruped_lab.assets.custom_quad import CUSTOM_QUAD_FEET_USD_PATH

    for overrides in ([], ["physics=isaacsim_physx"], ["physics=physx"]):
        env_cfg, agent_cfg = _resolve(RUBBLE, overrides)
        physics = env_cfg.sim.physics
        assert type(physics).__name__ == "PhysxCfg" and physics.enable_external_forces_every_iteration is False
        assert env_cfg.sim.use_newton_actuators is False
    for backend in ("newton_mjwarp", "newton_kamino", "ovphysx"):
        with pytest.raises(ValueError, match="Unknown preset"):
            _resolve(RUBBLE, [f"physics={backend}"])

    env_cfg, agent_cfg = _resolve(RUBBLE)
    robot = env_cfg.scene.robot
    assert robot.spawn.usd_path == str(CUSTOM_QUAD_FEET_USD_PATH) and robot.prim_path == "{ENV_REGEX_NS}/Robot"
    assert robot.init_state.pos == (0.0, 0.0, 0.5) and robot.actuators["base_legs"].joint_velocity_limit == 21.0
    assert env_cfg.scene.num_envs == 4096 and env_cfg.episode_length_s == 20.0
    generator = env_cfg.scene.terrain.terrain_generator
    assert generator.curriculum and (generator.num_rows, generator.num_cols) == (10, 20)
    assert env_cfg.curriculum.terrain_levels.func.__name__ == "terrain_levels_tracking"
    assert env_cfg.scene.terrain.max_init_terrain_level == 5
    assert env_cfg.events.push_robot is not None and env_cfg.events.reset_base.params["pose_range"]["z"] == (0.0, 0.2)
    assert env_cfg.scene.height_scanner.update_period == 0.0 and env_cfg.observations.policy.enable_corruption
    assert (agent_cfg.max_iterations, agent_cfg.save_interval) == (2000, 100)
    assert agent_cfg.experiment_name == "custom_quad_rubble"

    play_cfg, _ = _resolve(RUBBLE, play_mode=True)
    generator = play_cfg.scene.terrain.terrain_generator
    assert play_cfg.scene.num_envs <= 50
    assert (generator.num_rows, generator.num_cols, generator.curriculum) == (5, 5, False)
    assert play_cfg.events.push_robot is None and play_cfg.observations.policy.enable_corruption is False
    assert play_cfg.scene.terrain.max_init_terrain_level is None


def test_rubble_task_keeps_the_rough_policy_interface() -> None:
    """Same observation terms, actions, timing, height scanner, command box and network as the rough task."""
    from isaaclab.managers import ObservationTermCfg

    rubble, rubble_agent = _resolve(RUBBLE)
    rough, rough_agent = _resolve(ROUGH)
    group, rough_group = rubble.observations.policy, rough.observations.policy

    def terms(g: object) -> list[str]:
        return [n for n in g.__dataclass_fields__ if isinstance(getattr(g, n), ObservationTermCfg)]

    names = terms(group)
    assert names == terms(rough_group)
    for name in names:
        term, rough_term = getattr(group, name), getattr(rough_group, name)
        assert term.func is rough_term.func and term.params == rough_term.params, name
        assert (term.noise, term.clip, term.scale) == (rough_term.noise, rough_term.clip, rough_term.scale), name
    assert group.concatenate_terms and group.enable_corruption == rough_group.enable_corruption
    a, b = rubble.actions.joint_pos, rough.actions.joint_pos
    assert (a.scale, a.use_default_offset, a.joint_names) == (b.scale, b.use_default_offset, b.joint_names)
    assert (rubble.sim.dt, rubble.decimation) == (rough.sim.dt, rough.decimation) == (0.005, 4)
    # the rough task's execution settings: Isaac Lab's actuator path and the same Isaac Sim PhysX preset
    assert rubble.sim.physics == rough.sim.physics and rubble.sim.use_newton_actuators is False
    scan, rough_scan = rubble.scene.height_scanner, rough.scene.height_scanner
    assert (scan.prim_path, scan.offset.pos, scan.ray_alignment) == (rough_scan.prim_path, rough_scan.offset.pos, "yaw")
    assert scan.pattern_cfg == rough_scan.pattern_cfg and scan.mesh_prim_paths == rough_scan.mesh_prim_paths
    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        assert getattr(rubble.commands.base_velocity.ranges, axis) == getattr(rough.commands.base_velocity.ranges, axis)
    # the default pose and the motor model stay the robot's: the action means what it means in the rough task
    robot, rough_robot = rubble.scene.robot, rough.scene.robot
    assert robot.init_state.joint_pos == rough_robot.init_state.joint_pos
    for key in ("stiffness", "damping", "actuator_effort_limit", "saturation_effort", "actuator_velocity_limit"):
        assert getattr(robot.actuators["base_legs"], key) == getattr(rough_robot.actuators["base_legs"], key), key
    assert rubble_agent.obs_groups == rough_agent.obs_groups == {"actor": ["policy"], "critic": ["policy"]}
    for model in ("actor", "critic"):
        a, b = getattr(rubble_agent, model), getattr(rough_agent, model)
        assert (a.hidden_dims, a.activation, a.obs_normalization) == (b.hidden_dims, b.activation, b.obs_normalization)
    assert rubble_agent.actor.distribution_cfg.init_std == rough_agent.actor.distribution_cfg.init_std == 1.0
    algo = rubble_agent.algorithm
    assert (algo.value_loss_coef, algo.entropy_coef) == (1.0, 0.005)
    assert (algo.schedule, algo.learning_rate, algo.desired_kl) == ("adaptive", 1e-3, 0.01)


def test_rubble_terrain_ranges() -> None:
    """Shares in whole curriculum columns, slopes up to 28 deg, steps up to 0.18 m; the terrain builds on the CPU."""
    import numpy as np

    from isaaclab.terrains import TerrainGenerator
    from isaaclab.utils import replace

    from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import MAX_SLOPE, RUBBLE_TERRAINS_CFG

    sub = RUBBLE_TERRAINS_CFG.sub_terrains
    shares = np.array([s.proportion for s in sub.values()])
    assert shares.sum() == pytest.approx(1.0)
    # the generator's column assignment (TerrainGenerator._generate_curriculum_terrains): whole columns per type
    columns = [int(np.min(np.where(i / 20 + 0.001 < np.cumsum(shares))[0])) for i in range(20)]
    assert np.bincount(columns, minlength=len(sub)).tolist() == [round(20 * s) for s in shares]
    assert math.degrees(math.atan(MAX_SLOPE)) == pytest.approx(28.0)
    assert sub["slope"].slope_range == sub["pit"].slope_range == (0.0, MAX_SLOPE) and sub["pit"].inverted
    assert sub["stairs"].step_height_range == sub["stairs_inv"].step_height_range == (0.03, 0.18)
    assert 2 * sub["boxes"].grid_height_range[1] <= 0.18 + 1e-9  # neighbouring boxes are drawn in [-h, h]
    assert sub["debris"].obstacle_height_mode == "fixed" and sub["debris"].obstacle_height_range == (0.03, 0.18)
    assert max(sub["rubble"].noise_range) <= 0.08 and max(sub["rubble_coarse"].noise_range) <= 0.1

    generator = TerrainGenerator(replace(RUBBLE_TERRAINS_CFG, curriculum=True, seed=0), device="cpu")
    assert generator.terrain_origins.shape == (10, 20, 3) and np.isfinite(generator.terrain_mesh.vertices).all()
    # along the centre line of a slope tile (y = 4 m) at the highest difficulty the face rises at MAX_SLOPE from the
    # tile's border to the height of the platform
    slope_cfg = replace(sub["slope"], size=RUBBLE_TERRAINS_CFG.size)
    mesh = slope_cfg.function(1.0, slope_cfg)[0][0]
    on_line = np.abs(mesh.vertices[:, 1] - 4.0) < 0.5 * RUBBLE_TERRAINS_CFG.horizontal_scale
    x, height = mesh.vertices[on_line, 0], mesh.vertices[on_line, 2]
    ramp = (x > 0.5) & (x < 2.0)
    assert np.polyfit(x[ramp], height[ramp], 1)[0] == pytest.approx(MAX_SLOPE, rel=0.02)


def test_rubble_commands_follow_the_path_follower() -> None:
    """Most commands walk forward at 0.3-0.7 m/s; turns on the spot, standing, faster walking and the rough box."""
    from isaaclab.utils import replace

    from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import RUBBLE_COMMAND_MODES
    from quadruped_lab.tasks.locomotion.mdp import MixedVelocityCommandCfg
    from quadruped_lab.tasks.locomotion.mdp.commands import MixedVelocityCommand, mode_tensors, sample_mixed_commands

    env_cfg, _ = _resolve(RUBBLE)
    cmd_cfg = env_cfg.commands.base_velocity
    assert isinstance(cmd_cfg, MixedVelocityCommandCfg) and cmd_cfg.heading_command is False
    assert cmd_cfg.resampling_time_range == (4.0, 8.0) and set(cmd_cfg.modes) == set(RUBBLE_COMMAND_MODES)
    # override a mode from the command line, as Hydra does it
    tuned, _ = _resolve(RUBBLE, ["env.commands.base_velocity.modes.walk.weight=0.3"])
    assert tuned.commands.base_velocity.modes["walk"].weight == 0.3

    weights, low, high, either_way = mode_tensors(cmd_cfg.modes)
    command, mode = sample_mixed_commands(weights, low, high, either_way, 200_000, torch.Generator().manual_seed(0))
    names = list(cmd_cfg.modes)
    share = torch.bincount(mode, minlength=len(names)).float() / len(mode)
    assert share.tolist() == pytest.approx((weights / weights.sum()).tolist(), abs=0.005)
    by_mode = {name: command[mode == i] for i, name in enumerate(names)}
    assert (by_mode["stand"] == 0).all()
    turn = by_mode["turn"]
    assert (turn[:, :2] == 0).all() and turn[:, 2].abs().min() >= 0.4 and turn[:, 2].abs().max() <= 1.0
    assert (turn[:, 2] > 0).float().mean() == pytest.approx(0.5, abs=0.01)  # left and right alike
    walk = by_mode["walk"]
    assert walk[:, 0].min() >= 0.3 and walk[:, 0].max() <= 0.7 and walk[:, 1].abs().max() <= 0.25
    assert walk[:, 2].abs().max() <= 0.9  # the follower's yaw-rate limit on arcs
    assert by_mode["fast"][:, 0].max() <= 1.0 and command.abs().max() <= 1.0
    forward = (command[:, 0] >= 0.3) & (command[:, 0] <= 0.7)
    assert forward.float().mean() > 0.5
    assert sample_mixed_commands(weights, low, high, either_way, 0)[0].shape == (0, 3)
    with pytest.raises(ValueError, match="positive weight"):
        mode_tensors({"bad": replace(RUBBLE_COMMAND_MODES["walk"], weight=0.0)})
    with pytest.raises(ValueError, match="is empty"):
        mode_tensors({"bad": replace(RUBBLE_COMMAND_MODES["walk"], lin_vel_x=(0.7, 0.3))})

    # the command term on a stand-in env: zero commands for standing envs, no heading control, modes in range
    term = MixedVelocityCommand(replace(cmd_cfg, debug_vis=False), _stub_env(4096))
    term.reset()
    term.compute(0.02)
    assert (term.command[term.is_standing_env] == 0).all() and not term.is_heading_env.any()
    assert torch.equal(term.is_standing_env, term.mode == names.index("stand"))
    assert term.time_left.min() >= 4.0 - 0.02 - 1e-6 and term.time_left.max() <= 8.0
    with pytest.raises(ValueError, match="heading_command"):
        MixedVelocityCommand(replace(cmd_cfg, debug_vis=False, heading_command=True), _stub_env(8))
    modes = dict(cmd_cfg.modes, fast=replace(cmd_cfg.modes["fast"], lin_vel_x=(0.7, 1.5)))
    with pytest.raises(ValueError, match="exceeds the command range"):
        MixedVelocityCommand(replace(cmd_cfg, debug_vis=False, modes=modes), _stub_env(8))


def test_rubble_rewards_use_the_real_feet() -> None:
    """Feet air time on the feet, calf and hip contacts penalized, falls are trunk or thigh contacts, new terms."""
    from isaaclab.envs import mdp as base_mdp

    from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import RUBBLE_BASE_HEIGHT
    from quadruped_lab.tasks.locomotion.mdp import lin_vel_overspeed_l2

    env_cfg, _ = _resolve(RUBBLE)
    r = env_cfg.rewards
    assert r.feet_air_time.params["sensor_cfg"].body_names == ".*_foot" and r.feet_air_time.weight == 0.125
    assert r.undesired_contacts.params["sensor_cfg"].body_names == [".*_calf", ".*_hip"]
    assert r.undesired_contacts.weight == -1.0
    assert env_cfg.terminations.base_contact.params["sensor_cfg"].body_names == ["trunk", ".*_thigh"]
    assert r.base_height_l2.func is base_mdp.base_height_l2 and r.base_height_l2.weight == -20.0
    assert r.base_height_l2.params["target_height"] == RUBBLE_BASE_HEIGHT == 0.55
    assert r.base_height_l2.params["sensor_cfg"].name == "height_scanner"
    assert r.lin_vel_overspeed_l2.func is lin_vel_overspeed_l2 and r.lin_vel_overspeed_l2.weight == -2.0
    assert r.termination_penalty.func is base_mdp.is_terminated and r.termination_penalty.weight == -100.0
    assert r.alive.func is base_mdp.is_alive and r.alive.weight == 1.0
    assert (r.track_lin_vel_xy_exp.weight, r.track_ang_vel_z_exp.weight) == (3.0, 1.5)
    assert r.dof_torques_l2.weight == -1.0e-4
    assert r.lean_l2.weight == -5.0 and r.flat_orientation_l2.weight == 0.0
    # every reward and termination reads a body the contact sensor covers (all links of the robot)
    assert env_cfg.scene.contact_forces.prim_path == "{ENV_REGEX_NS}/Robot/[^/]*"

    # overspeed: nothing within the margin of the command, then the squared excess
    speed = torch.tensor([[0.7, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.0, 0.0], [2.2, 0.0, 0.3], [0.0, 0.0, 0.0]])
    command = torch.tensor([[0.7, 0.0, 0.0]] * 4 + [[0.0, 0.0, 0.0]])
    penalty = lin_vel_overspeed_l2(_stub_env(5, speed, command), "base_velocity", margin=0.2)
    assert penalty.tolist() == pytest.approx([0.0, 0.0, 0.01, 1.3**2, 0.0], abs=1e-6)


def test_lean_is_measured_against_the_ground() -> None:
    """Parallel to a slope is no lean, upright on it is; on flat ground it is the lean against gravity."""
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

    from quadruped_lab.tasks.locomotion.mdp import lean_l2

    x, y = torch.meshgrid(torch.linspace(-0.8, 0.8, 17), torch.linspace(-0.5, 0.5, 11), indexing="ij")
    grid = torch.stack([x.flatten(), y.flatten(), torch.zeros(187)], dim=1) + torch.tensor([3.0, -7.0, 0.4])

    def turn(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> torch.Tensor:
        return quat_from_euler_xyz(*(torch.tensor([math.radians(a)]) for a in (roll, pitch, yaw)))[0]

    slope = turn(pitch=20.0)
    flat, hill = grid, quat_apply(slope.expand(187, 4), grid)
    torn = hill.clone()
    torn[::3] = float("inf")
    cases = [  # ground, trunk, lean [deg]
        (flat, turn(yaw=70.0), 0.0),
        (flat, turn(roll=15.0), 15.0),
        (hill, quat_mul(slope, turn(yaw=120.0)), 0.0),
        (hill, turn(), 20.0),
        (hill, quat_mul(slope, turn(roll=-10.0)), 10.0),
        (torn, slope, 0.0),
        (torch.full_like(flat, float("inf")), turn(roll=5.0), 5.0),  # nothing seen: as on flat ground
    ]
    hits, trunk = torch.stack([c[0] for c in cases]), torch.stack([c[1] for c in cases])
    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(root_quat_w=SimpleNamespace(torch=trunk))),
            "height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits))),
        }
    )
    expected = [math.sin(math.radians(c[2])) ** 2 for c in cases]
    assert lean_l2(env, SceneEntityCfg("height_scanner")).tolist() == pytest.approx(expected, abs=1e-5)
