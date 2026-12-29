"""The settings of the rescue tasks and their path-following command, without a simulator."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RESCUE_GO2 = "DroneLab-Rescue-Go2-v0"
BASE_GO2 = "Isaac-Velocity-Rough-UnitreeGo2"
RESCUE_QUAD = "DroneLab-Rescue-CustomQuad-v0"
BASE_QUAD = "Isaac-Velocity-Rough-Custom-Quad-v0"
RESCUE_RUBBLE = "DroneLab-Rescue-CustomQuad-Rubble-v0"
BASE_RUBBLE = "Isaac-Velocity-Rubble-Custom-Quad-v0"
RUBBLE_CFG = "quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg"
POLICY_TERMS = [
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos",
    "joint_vel",
    "actions",
    "height_scan",
]
_GROUP_SETTINGS = {
    "concatenate_terms",
    "concatenate_dim",
    "enable_corruption",
    "history_length",
    "flatten_history_dim",
    "history_order",
}


def _parse(task, overrides=()):
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401

    if task in (RESCUE_QUAD, BASE_QUAD, RESCUE_RUBBLE, BASE_RUBBLE):
        pytest.importorskip("quadruped_lab")
        import quadruped_lab.tasks  # noqa: F401  (registers the custom quadruped's velocity tasks)
    if task in (RESCUE_RUBBLE, BASE_RUBBLE):
        pytest.importorskip(RUBBLE_CFG)
    return parse_env_cfg(task, device="cpu", overrides=list(overrides))


def _terms(group):
    return [k for k, v in group.__dict__.items() if k not in _GROUP_SETTINGS and v is not None]


def _check_policy_interface(cfg, base):
    """The checkpoint of ``base`` sees exactly the same inputs and drives the same robot in ``cfg``."""
    pol, bpol = cfg.observations.policy, base.observations.policy
    assert _terms(pol) == _terms(bpol) == POLICY_TERMS
    for name in POLICY_TERMS:
        t, b = getattr(pol, name), getattr(bpol, name)
        assert t.func is b.func and t.params == b.params and t.scale == b.scale and t.clip == b.clip, name
        assert t.history_length == b.history_length, name
    assert pol.concatenate_terms and pol.enable_corruption is False  # play semantics: no noise
    active = [k for k, v in cfg.observations.__dict__.items() if v is not None]
    assert active == [k for k, v in base.observations.__dict__.items() if v is not None]
    a, b = cfg.actions.joint_pos, base.actions.joint_pos
    assert (a.scale, a.use_default_offset, a.joint_names) == (b.scale, b.use_default_offset, b.joint_names)
    assert (cfg.sim.dt, cfg.decimation) == (base.sim.dt, base.decimation) == (0.005, 4)
    robot, brobot = cfg.scene.robot, base.scene.robot
    assert robot.spawn.usd_path == brobot.spawn.usd_path
    assert robot.init_state == brobot.init_state and robot.actuators == brobot.actuators
    hs, bhs = cfg.scene.height_scanner, base.scene.height_scanner
    assert (hs.prim_path, hs.offset.pos, hs.ray_alignment) == (bhs.prim_path, bhs.offset.pos, bhs.ray_alignment)
    assert (hs.pattern_cfg.resolution, list(hs.pattern_cfg.size)) == (
        bhs.pattern_cfg.resolution,
        list(bhs.pattern_cfg.size),
    )
    assert hs.mesh_prim_paths == ["/World/ground"]
    cmd, bcmd = cfg.commands.base_velocity, base.commands.base_velocity
    for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        assert tuple(getattr(cmd.ranges, k)) == tuple(getattr(bcmd.ranges, k)), k


def _check_rescue_mdp(cfg, base):
    from drone_lab.tasks.rescue.mdp import PathFollowCommandCfg, reset_root_on_route, route_complete
    from drone_lab.terrain import SURVEY_TERRAIN_CFG

    ter = cfg.scene.terrain
    assert ter.terrain_type == "generator" and ter.use_terrain_origins is False
    gen = ter.terrain_generator
    assert gen.seed == SURVEY_TERRAIN_CFG.seed and gen.size == SURVEY_TERRAIN_CFG.size
    assert (gen.num_rows, gen.num_cols, gen.border_width) == (4, 4, 6.0) and gen.curriculum is False
    assert sorted(gen.sub_terrains) == sorted(SURVEY_TERRAIN_CFG.sub_terrains)
    assert [k for k, v in cfg.curriculum.__dict__.items() if v is not None] == []
    cmd = cfg.commands.base_velocity
    assert isinstance(cmd, PathFollowCommandCfg) and cmd.asset_name == "robot"
    assert 0.0 < cmd.cruise_speed <= cmd.ranges.lin_vel_x[1] and cmd.resampling_time_range[0] >= 1e6
    ev = {k: v for k, v in cfg.events.__dict__.items() if v is not None}
    assert set(ev) == {"physics_material", "reset_base", "reset_robot_joints"}
    assert ev["reset_base"].func is reset_root_on_route and ev["reset_robot_joints"].params["position_range"] == (1, 1)
    terms = {k: v for k, v in cfg.terminations.__dict__.items() if v is not None}
    assert set(terms) == {"time_out", "base_contact", "flipped", "goal_reached"}
    assert terms["goal_reached"].func is route_complete and terms["goal_reached"].time_out is True
    # a fall means what it meant in training
    bc = base.terminations.base_contact.params["sensor_cfg"].body_names
    assert terms["base_contact"].params["sensor_cfg"].body_names == bc
    assert cfg.scene.num_envs == 1 and cfg.episode_length_s >= 120.0
    # play mode keeps the survey area intact (the velocity base would shrink it to 5 x 5 tiles)
    cfg.play_mode()
    assert cfg.scene.terrain.terrain_generator.num_rows == 4 and cfg.observations.policy.enable_corruption is False


@pytest.mark.parametrize(
    ("task", "env_cfg", "base_agent"),
    [
        (
            RESCUE_GO2,
            "drone_lab.tasks.rescue.config.go2.rescue_env_cfg:RescueGo2EnvCfg",
            "isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg:UnitreeGo2RoughPPORunnerCfg",
        ),
        (
            RESCUE_QUAD,
            "drone_lab.tasks.rescue.config.custom_quad.rescue_env_cfg:RescueCustomQuadEnvCfg",
            "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg:CustomQuadRoughPPORunnerCfg",
        ),
        (
            RESCUE_RUBBLE,
            "drone_lab.tasks.rescue.config.custom_quad.rescue_rubble_env_cfg:RescueCustomQuadRubbleEnvCfg",
            "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg:CustomQuadRubblePPORunnerCfg",
        ),
    ],
)
def test_rescue_task_registrations(task, env_cfg, base_agent):
    pytest.importorskip("isaaclab_tasks")
    import gymnasium as gym

    import drone_lab.tasks  # noqa: F401

    spec = gym.spec(task)
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == env_cfg
    # the base task's runner, so `isaaclab play` takes the base task's checkpoint
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == base_agent


def test_go2_rescue_task_keeps_the_go2_policy_interface():
    cfg, base = _parse(RESCUE_GO2), _parse(BASE_GO2)
    _check_policy_interface(cfg, base)
    assert cfg.actions.joint_pos.scale == 0.25
    assert cfg.sim.use_newton_actuators == base.sim.use_newton_actuators
    # physics: the backend the checkpoint was trained on by default, PhysX selectable
    assert type(cfg.sim.physics).__name__ == "NewtonCfg"
    assert type(_parse(RESCUE_GO2, ["physics=isaacsim_physx"]).sim.physics).__name__ == "PhysxCfg"
    _check_rescue_mdp(cfg, base)
    # the plain survey terrain in rocky soil with a collision-free person at the goal
    assert cfg.scene.terrain.visual_material.mdl_path.endswith("Soil_Rocky.mdl")
    assert cfg.scene.terrain.visual_material.world_or_object is True
    assert cfg.scene.person.spawn.collision_props.collision_enabled is False
    assert getattr(cfg.scene, "sar_site", None) is None


def test_custom_quad_rescue_task_keeps_its_policy_interface_on_physx():
    cfg, base = _parse(RESCUE_QUAD), _parse(BASE_QUAD)
    from drone_lab.tasks.rescue.site import RescueSiteCfg

    _check_policy_interface(cfg, base)
    assert cfg.actions.joint_pos.scale == 0.25 and cfg.scene.height_scanner.prim_path == "{ENV_REGEX_NS}/Robot/trunk"
    assert cfg.scene.robot.spawn.usd_path.endswith("custom_quad/robot.usd")
    # Isaac Sim PhysX only, with the execution settings under which the converted 2.x checkpoint walks as in 2.3.2
    for overrides in ((), ("physics=isaacsim_physx",)):
        c = _parse(RESCUE_QUAD, overrides)
        assert type(c.sim.physics).__name__ == "PhysxCfg" and type(base.sim.physics).__name__ == "PhysxCfg"
        assert c.sim.physics.enable_external_forces_every_iteration is False and c.sim.use_newton_actuators is False
        assert c.sim.physics.gpu_max_rigid_patch_count == base.sim.physics.gpu_max_rigid_patch_count
    for backend in ("newton_mjwarp", "physx"):
        with pytest.raises(ValueError):
            _parse(RESCUE_QUAD, [f"physics={backend}"])
    _check_rescue_mdp(cfg, base)
    assert cfg.terminations.base_contact.params["sensor_cfg"].body_names == ["trunk", ".*_thigh"]
    # respawn like the training resets: from the init height (0.719 m) above the ground
    assert cfg.commands.base_velocity.spawn_height_offset == 0.0
    # the drone mission's dressed site (seed 0) on the scene's own terrain, its lights, no extra person
    site = cfg.scene.sar_site
    assert site.prim_path == "/World/sar" and isinstance(site.spawn, RescueSiteCfg) and site.spawn.seed == 0
    assert site.spawn.func == "drone_lab.tasks.rescue.site:spawn_rescue_site"
    assert site.spawn.terrain_generator.seed == cfg.scene.terrain.terrain_generator.seed
    assert cfg.scene.terrain.visual_material is None and cfg.scene.sun_light is not None
    assert cfg.scene.person is None
    assert _parse(RESCUE_QUAD, ["env.scene.sar_site.spawn.seed=3"]).scene.sar_site.spawn.seed == 3


def test_mapping_sensor_sees_the_terrain_and_every_site_object():
    pytest.importorskip("isaaclab_tasks")
    from drone_lab.sar.scene import SarSiteCfg, scenario_for
    from drone_lab.tasks.rescue.rescue_env_cfg import MAPPING_SENSOR, add_mapping_sensor

    cfg, base = _parse(RESCUE_QUAD), _parse(BASE_QUAD)
    assert getattr(cfg.scene, MAPPING_SENSOR, None) is None  # only when a walk asks for it
    objects = scenario_for(SarSiteCfg(seed=0)).ground_truth()["objects"]
    add_mapping_sensor(cfg, objects)
    _check_policy_interface(cfg, base)  # the policy's inputs and its height scanner are untouched
    sensor = getattr(cfg.scene, MAPPING_SENSOR)
    assert type(sensor).__name__ == "MultiMeshRayCasterCfg"
    assert sensor.prim_path == cfg.scene.height_scanner.prim_path == "{ENV_REGEX_NS}/Robot/trunk"
    assert sensor.ray_alignment == "yaw" and sensor.max_distance == 8.0 and sensor.offset.pos == (0.0, 0.0, 0.15)
    targets = sensor.mesh_prim_paths
    assert targets[0] == "/World/ground" and len(targets) == 1 + len(objects)
    by_name = {o["name"]: t for o, t in zip(objects, targets[1:], strict=True)}
    assert all(not t.track_mesh_transforms for t in targets[1:])
    assert by_name["crate_03"].prim_expr == "/World/sar/objects/crate_03"
    trunk = by_name["tree_00"].prim_expr
    assert re.fullmatch(trunk, "/World/sar/objects/tree_00/Douglas_Fir_trunk")
    assert not re.fullmatch(trunk, "/World/sar/objects/tree_00/Douglas_Fir_branchL_instancer/Douglas_Fir_branchL")
    assert not re.fullmatch(trunk, "/World/sar/objects/tree_01/Red_Ash_trunk")
    assert sum(o["category"] == "tree" for o in objects) == sum(t.prim_expr.endswith("_trunk") for t in targets[1:])
    # 24 rings from 40 deg down to 10 deg up, a ray every 1.5 deg all around
    pytest.importorskip("torch")
    starts, directions = sensor.pattern_cfg.func(sensor.pattern_cfg, "cpu")
    assert directions.shape == (24 * 240, 3) and float(starts.abs().max()) == 0.0
    elevation = np.degrees(np.arcsin(directions[:, 2].numpy()))
    assert np.isclose(elevation.min(), -40.0, atol=1e-4) and np.isclose(elevation.max(), 10.0, atol=1e-4)
    # the plain terrain: the terrain only
    plain = _parse(RESCUE_QUAD)
    add_mapping_sensor(plain)
    assert getattr(plain.scene, MAPPING_SENSOR).mesh_prim_paths == ["/World/ground"]


def test_custom_quad_rubble_rescue_task_keeps_its_policy_interface_on_physx():
    cfg, base = _parse(RESCUE_RUBBLE), _parse(BASE_RUBBLE)
    old = _parse(RESCUE_QUAD)
    from isaaclab.utils import replace

    from drone_lab.tasks.rescue.config.custom_quad.rescue_rubble_env_cfg import RESPAWN_HEIGHT_OFFSET

    _check_policy_interface(cfg, base)
    _check_rescue_mdp(cfg, base)
    # the robot with sphere feet, the same physics as the 2.x policy's rescue task
    assert cfg.scene.robot.spawn.usd_path.endswith("custom_quad/robot_feet.usd")
    for overrides in ((), ("physics=isaacsim_physx",)):
        c = _parse(RESCUE_RUBBLE, overrides)
        assert c.sim.physics == old.sim.physics and c.sim.use_newton_actuators is False
    for backend in ("newton_mjwarp", "physx"):
        with pytest.raises(ValueError):
            _parse(RESCUE_RUBBLE, [f"physics={backend}"])
    # the same site and the same path follower as the 2.x policy's rescue task; observations as in training
    assert cfg.scene.sar_site.spawn == old.scene.sar_site.spawn and cfg.scene.person is None
    assert cfg.commands.base_velocity == replace(old.commands.base_velocity, spawn_height_offset=RESPAWN_HEIGHT_OFFSET)
    assert cfg.scene.height_scanner.update_period == base.scene.height_scanner.update_period == 0.0
    assert cfg.terminations.flipped == old.terminations.flipped
    assert cfg.terminations.goal_reached == old.terminations.goal_reached
    # placed on the route 0.65 m up: within the 0.5-0.7 m the training resets drop it from
    spawn = cfg.scene.robot.init_state.pos[2] + RESPAWN_HEIGHT_OFFSET
    z_lo, z_hi = base.events.reset_base.params["pose_range"]["z"]
    assert base.scene.robot.init_state.pos[2] + z_lo <= spawn <= base.scene.robot.init_state.pos[2] + z_hi


def test_apply_rescue_task_is_robot_agnostic():
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

    from drone_lab.tasks.rescue.rescue_env_cfg import apply_rescue_task, person_asset_cfg, use_plain_terrain

    cfg = UnitreeGo2RoughEnvCfg()
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.5, 0.8)
    person = person_asset_cfg((1.0, 2.0), 0.3, lying=True, yaw=0.0)
    apply_rescue_task(cfg, num_envs=3, episode_length_s=99.0, person=person)
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-0.5, 0.8)
    assert cfg.scene.num_envs == 3 and cfg.episode_length_s == 99.0 and cfg.scene.person is person
    # lying on the back: -90 deg about X (the characters face -Y), head along +Y at yaw 0, feet 0.9 m from the centre
    assert np.allclose(person.init_state.pos, (1.0, 1.1, 0.49))
    qx, qy, qz, qw = person.init_state.rot
    assert np.allclose([qy, qz], 0.0, atol=1e-12) and np.isclose(qx, -qw) and np.isclose(qw, np.sqrt(0.5))
    # same rotation as the SAR scenario's lying_face_up (so both scenes put people down the same way)
    from drone_lab.sar.placement import pose_quaternion

    assert np.allclose(pose_quaternion("lying_face_up"), person.init_state.rot)
    standing = person_asset_cfg((1.0, 2.0), 0.3)
    assert standing.init_state.pos == (1.0, 2.0, 0.3) and np.allclose(standing.init_state.rot, (0, 0, 0, 1))
    # the dressed site instead of one person, and back
    site_cfg = apply_rescue_task(UnitreeGo2RoughEnvCfg(), site_seed=4, person=person)
    assert site_cfg.scene.sar_site.spawn.seed == 4 and site_cfg.scene.person is None
    assert site_cfg.scene.sar_site.spawn.terrain_generator == site_cfg.scene.terrain.terrain_generator
    assert site_cfg.scene.terrain.visual_material is None
    use_plain_terrain(site_cfg, person)
    assert site_cfg.scene.sar_site is None and site_cfg.scene.sun_light is None and site_cfg.scene.person is person
    assert site_cfg.scene.terrain.visual_material.mdl_path.endswith("Soil_Rocky.mdl")


def test_textured_site_terrain_stays_a_plain_collider():
    pytest.importorskip("isaaclab")
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from drone_lab.tasks.rescue.site import move_ground_materials_to_visual_mesh

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/ground/terrain").AddTranslateOp().Set((1.0, 2.0, 0.0))
    mesh = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/mesh")
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 0.2), (0, 1, 0.1)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    physics_material = UsdShade.Material.Define(stage, "/World/ground/terrain/physicsMaterial")
    UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        physics_material, UsdShade.Tokens.strongerThanDescendants, "physics"
    )
    binding = UsdShade.MaterialBindingAPI(mesh.GetPrim())
    looks = {name: UsdShade.Material.Define(stage, f"/World/sar/Looks/ground_{name}") for name in ("grass", "soil")}
    for i, (name, material) in enumerate(looks.items()):
        subset = binding.CreateMaterialBindSubset(f"ground_{name}", [i], UsdGeom.Tokens.face)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material, UsdShade.Tokens.strongerThanDescendants)
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)

    assert move_ground_materials_to_visual_mesh("/World/ground", "/World/sar/ground_visual", stage=stage) == 2
    # the collider: same geometry and physics material, no subsets, hidden
    prim = mesh.GetPrim()
    assert prim.HasAPI(UsdPhysics.CollisionAPI) and not UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))
    assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0].GetPath() == Sdf.Path(
        "/World/ground/terrain/physicsMaterial"
    )
    assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
    # the copy: same faces in world coordinates, the subsets with their materials, no collider
    visual = stage.GetPrimAtPath("/World/sar/ground_visual")
    assert visual.GetTypeName() == "Mesh" and not visual.HasAPI(UsdPhysics.CollisionAPI)
    assert list(UsdGeom.Mesh(visual).GetFaceVertexIndicesAttr().Get()) == [0, 1, 2, 0, 2, 3]
    world = UsdGeom.Xformable(visual).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert np.allclose(world.ExtractTranslation(), (1.0, 2.0, 0.0))
    subsets = {s.GetPrim().GetName(): s for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(visual))}
    assert sorted(subsets) == ["ground_grass", "ground_soil"]
    for i, name in enumerate(("grass", "soil")):
        sub = subsets[f"ground_{name}"]
        assert list(sub.GetIndicesAttr().Get()) == [i] and sub.GetFamilyNameAttr().Get() == "materialBind"
        bound = UsdShade.MaterialBindingAPI(sub.GetPrim()).GetDirectBinding().GetMaterialPath()
        assert bound == Sdf.Path(f"/World/sar/Looks/ground_{name}")
    assert UsdGeom.Imageable(visual).ComputeVisibility() == UsdGeom.Tokens.inherited
    # nothing left to move: no second copy
    assert move_ground_materials_to_visual_mesh("/World/ground", "/World/sar/other", stage=stage) == 0
    assert not stage.GetPrimAtPath("/World/sar/other").IsValid()


class _StandInEnv:
    """Just enough of an Isaac Lab env for the path-following command and the reset event."""

    def __init__(self, n: int):
        import torch

        self.num_envs = n
        self.device = "cpu"
        self.step_dt = 0.02
        data = SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=torch.zeros(n, 3)), heading_w=SimpleNamespace(torch=torch.zeros(n))
        )
        self.robot = SimpleNamespace(
            cfg=SimpleNamespace(init_state=SimpleNamespace(pos=(0.0, 0.0, 0.5))),
            data=data,
            is_initialized=True,
            written={},
            write_root_pose_to_sim_index=self._write_pose,
            write_root_velocity_to_sim_index=lambda root_velocity, env_ids: None,
        )
        self.scene = {"robot": self.robot}
        registry = SimpleNamespace(clear_debug_vis_callback=lambda term: None, add_debug_vis_callback=lambda t: None)
        self.sim = SimpleNamespace(vis_marker_registry=registry)
        self.termination_manager = SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
        self.term = None
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)

    def _write_pose(self, root_pose, env_ids):
        for k, e in enumerate(env_ids.tolist()):
            self.robot.written[e] = root_pose[k].numpy().copy()
            self.robot.data.root_pos_w.torch[e] = root_pose[k, :3]

    def place(self, xy, yaw):
        import torch

        self.robot.data.root_pos_w.torch[:, :2] = torch.as_tensor(np.asarray(xy, dtype=np.float32))
        self.robot.data.heading_w.torch[:] = torch.as_tensor(np.asarray(yaw, dtype=np.float32))


def _command(n: int, path: np.ndarray | None = None, **cfg_fields):
    """``(env, command, path)`` for ``n`` robots on ``path``, by default a gentle 10 m curve on flat ground."""
    pytest.importorskip("isaaclab")
    pytest.importorskip("torch")
    from drone_lab.tasks.rescue.mdp.commands import PathFollowCommand
    from drone_lab.tasks.rescue.mdp.commands_cfg import PathFollowCommandCfg

    env = _StandInEnv(n)
    if path is None and "path_file" not in cfg_fields:
        path = np.column_stack([np.linspace(0.0, 10.0, 101), 0.5 * np.sin(np.linspace(0.0, 3.0, 101))])
    if path is not None:
        cfg_fields = {"path_xy": path.tolist(), "path_z": [0.0] * len(path), **cfg_fields}
    cfg = PathFollowCommandCfg(asset_name="robot", debug_vis=False, **cfg_fields)
    env.term = PathFollowCommand(cfg, env)
    return env, env.term, path


def test_path_follow_command_without_new_routes_is_the_plain_follower():
    from drone_lab.teaming.follower import PurePursuitFollower

    env, term, path = _command(3)
    plain = [PurePursuitFollower(path, term.follower_cfg) for _ in range(3)]
    rng = np.random.default_rng(0)
    xy = np.zeros((3, 2))
    for k in range(40):
        xy = xy + rng.uniform(0.0, 0.05, (3, 2)) * [1.0, 0.2]
        yaw = rng.uniform(-0.2, 0.2, 3)
        env.place(xy, yaw)
        term.compute(0.02)
        x32, y32 = xy.astype(np.float32).astype(float), yaw.astype(np.float32).astype(float)
        for i, f in enumerate(plain):
            out = f.compute(x32[i, 0], x32[i, 1], y32[i])
            assert np.allclose(term.command[i].numpy(), (out.vx, out.vy, out.wz), atol=1e-6), (k, i)
            assert term.progress_s[i] == out.progress_m
    assert all(r is term.planned_route for r in term.routes) and term.pose_source is None
    assert np.allclose(term.follow_xy, x32) and term.path_length == term.planned_route.length
    assert term.route_pose(2.0) == term.route_pose(2.0, 1)


def test_path_follow_command_takes_new_routes_and_a_pose_source():
    env, term, path = _command(2)
    env.place([[2.0, 0.0], [2.0, 0.0]], [0.0, 0.0])
    term.compute(0.02)
    assert term.progress_s[1] > 1.5
    detour = np.column_stack([np.linspace(2.0, 10.0, 81), np.full(81, 1.0)])
    term.set_route(1, detour, np.zeros(81))
    assert term.routes[1].length == 8.0 and term.routes[0] is term.planned_route
    assert term.progress_s[1] == 0.0 and not term.goal_reached[1] and term.distance_to_goal[1] == 8.0
    assert np.allclose(
        term._route_marker_points[:, 1].numpy(),
        np.interp(term._route_marker_points[:, 0].numpy(), path[:, 0], path[:, 1]),
        atol=1e-5,
    )
    term.set_route(0, detour, np.zeros(81))  # env 0's route is the one the markers show
    assert np.allclose(term._route_marker_points[:, 1].numpy(), 1.0)
    term.compute(0.02)
    assert term.cross_track[1] > 0.9  # the new route is 1 m to the robot's left
    assert term.route_pose(1.0, 1)[:2] == (3.0, 1.0) and term.route_pose(1.0)[:2] != (3.0, 1.0)
    for bad in (detour[:1], detour):
        with pytest.raises(ValueError):  # a route of one point, or with the wrong number of heights
            term.set_route(1, bad, np.zeros(3))

    # the followers steer by what the pose source says; it hears which envs were put down anew
    calls = []

    def shifted(xy, yaw, restarted):
        calls.append(restarted.tolist())
        return xy + np.array([0.0, 1.0]), yaw

    term.pose_source = shifted
    term.compute(0.02)
    assert calls == [[False, False]] and abs(term.cross_track[1]) < 0.05
    assert np.allclose(term.follow_xy[:, 1], 1.0)
    term._resample_command([1])
    term.compute(0.02)
    assert calls[-1] == [False, True]


def test_respawns_keep_the_new_route_and_episodes_start_on_the_planned_one():
    env, term, path = _command(2)
    import torch

    from drone_lab.tasks.rescue.mdp import reset_root_on_route

    detour = np.column_stack([np.linspace(2.0, 10.0, 81), np.full(81, 1.0)])
    term.set_route(1, detour, np.zeros(81))
    env.place([[4.0, 1.0], [4.0, 1.0]], [0.0, 0.0])
    term.compute(0.02)
    assert abs(term.progress_s[1] - 2.0) < 0.05
    # env 1 falls: it respawns where it fell on its new route, a little behind
    env.termination_manager.terminated = torch.tensor([False, True])
    reset_root_on_route(env, torch.tensor([1]))
    pose = env.robot.written[1]
    assert abs(pose[0] - (4.0 - term.cfg.respawn_backoff_m)) < 0.06 and abs(pose[1] - 1.0) < 1e-6
    assert term.routes[1] is not term.planned_route
    # a time-out (a new episode): back to the start of the planned route
    env.termination_manager.terminated = torch.tensor([False, False])
    reset_root_on_route(env, torch.tensor([1]))
    assert term.routes[1] is term.planned_route and term.respawn_s[1] == 0.0
    assert np.allclose(env.robot.written[1][:2], path[0], atol=1e-6)


def test_a_fall_right_after_a_new_route_respawns_on_it():
    env, term, path = _command(2)
    import torch

    from drone_lab.tasks.rescue.mdp import reset_root_on_route

    detour = np.column_stack([np.linspace(2.0, 10.0, 81), np.full(81, 1.0)])
    term.set_route(1, detour, np.zeros(81))
    # behind the new route's first point, so the progress on it is still 0 when the robot falls
    env.place([[1.9, 1.0], [1.9, 1.0]], [0.0, 0.0])
    term.compute(0.02)
    assert term.progress_s[1] == 0.0
    env.termination_manager.terminated = torch.tensor([False, True])
    reset_root_on_route(env, torch.tensor([1]))
    assert term.routes[1] is not term.planned_route and term.respawn_s[1] == 0.0
    assert np.allclose(env.robot.written[1][:2], detour[0], atol=1e-6)  # the start of its own route, not the pad


def _walk_stand_in(env, term, xs, ys) -> None:
    """Step the command with the robots at ``xs`` (robots x steps) one after another, facing +x."""
    for x in np.asarray(xs, dtype=float).T:
        env.place(np.column_stack([x, ys]), np.zeros(len(ys)))
        term.compute(0.02)


def test_path_follow_command_stops_at_the_line_across_a_final_leg():
    straight = np.column_stack([np.linspace(0.0, 6.0, 61), np.zeros(61)])
    env, term, _ = _command(2, straight, final_leg_m=2.0)
    plain_env, plain, _ = _command(2, straight)
    assert term.planned_route.final_leg_m == 2.0 and term.final_leg_m.tolist() == [2.0, 2.0]
    assert all(f.stops_at_line for f in term.followers) and not any(f.stops_at_line for f in plain.followers)
    assert plain.final_leg_m.tolist() == [0.0, 0.0]
    # robot 0 walks 0.4 m beside the leg up to 3 cm short of its end, robot 1 on it up to 0.2 m short
    xs = np.array([[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 5.97], [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 5.8]])
    for e, t in ((env, term), (plain_env, plain)):
        _walk_stand_in(e, t, xs, np.array([0.4, 0.0]))
    # the line stops robot 0 (outside the circle around the end) and lets robot 1 walk on to it (inside the circle)
    assert term.goal_reached.tolist() == [True, False] and plain.goal_reached.tolist() == [False, True]
    assert np.all(term.command[0].numpy() == 0.0) and term.command[1, 0] > 0.0
    # a new episode after a route of its own without a leg: back to the planned route and its final leg
    import torch

    from drone_lab.tasks.rescue.mdp import reset_root_on_route

    term.set_route(0, straight[10:] + [0.0, 1.0], np.zeros(51))
    assert term.final_leg_m.tolist() == [0.0, 2.0] and not term.followers[0].stops_at_line
    env.termination_manager.terminated = torch.tensor([False, False])
    reset_root_on_route(env, torch.tensor([0]))
    assert term.routes[0] is term.planned_route and term.followers[0].stops_at_line


def test_a_new_route_keeps_its_final_leg_through_a_fall_and_a_new_episode_restores_the_planned_one():
    env, term, path = _command(2)  # the planned route has no final leg
    import torch

    from drone_lab.tasks.rescue.mdp import reset_root_on_route

    detour = np.column_stack([np.linspace(2.0, 10.0, 81), np.full(81, 1.0)])
    term.set_route(1, detour, np.zeros(81), final_leg_m=2.0)
    assert term.final_leg_m.tolist() == [0.0, 2.0] and term.routes[1].final_leg_m == 2.0
    assert term.followers[1].stops_at_line and not term.followers[0].stops_at_line
    # robot 1 walks onto the leg and falls 1 m before its end: it respawns on the leg facing along it, behind where it
    # fell, on its own route and with that route's final leg
    _walk_stand_in(env, term, np.tile(np.arange(3.0, 9.01, 1.0), (2, 1)), np.array([0.0, 1.0]))
    assert abs(term.progress_s[1] - 7.0) < 0.05
    env.termination_manager.terminated = torch.tensor([False, True])
    reset_root_on_route(env, torch.tensor([1]))
    term._resample_command([1])
    pose = env.robot.written[1]  # x, y, z and the orientation (x, y, z, w)
    assert abs(pose[0] - (9.0 - term.cfg.respawn_backoff_m)) < 0.06 and abs(pose[1] - 1.0) < 1e-6
    assert abs(2.0 * np.arctan2(pose[5], pose[6])) < 1e-6  # facing along the leg (+x)
    assert term.routes[1] is not term.planned_route and term.final_leg_m[1] == 2.0
    # it walks on to the line: 0.2 m short of the end on the leg it keeps going (the circle around the end would
    # stop it there), 3 cm short it stops
    _walk_stand_in(env, term, [[9.0], [9.8]], np.array([0.0, 1.0]))
    assert not term.goal_reached[1] and term.command[1, 0] > 0.0
    _walk_stand_in(env, term, [[9.0], [9.97]], np.array([0.0, 1.0]))
    assert term.goal_reached[1] and np.all(term.command[1].numpy() == 0.0)
    # a time-out (a new episode): the planned route again, without a final leg
    env.termination_manager.terminated = torch.tensor([False, False])
    reset_root_on_route(env, torch.tensor([1]))
    assert term.routes[1] is term.planned_route and term.final_leg_m.tolist() == [0.0, 0.0]
    assert not term.followers[1].stops_at_line


def test_a_route_file_gives_the_final_leg_of_its_approach(tmp_path):
    straight = np.column_stack([np.linspace(0.0, 6.0, 61), np.zeros(61)])
    route = {"path_xy": straight.tolist(), "path_z": [0.0] * 61, "person_xy": [7.3, 0.0]}
    files = {
        "plan.json": ({**route, "plan": {"success": True, "approach": {"leg_m": 2.0}}}, 2.0),  # a finale's plan
        "own.json": ({**route, "approach": {"leg_m": 2.5}}, 2.5),  # a route file's own approach
        "fallback.json": ({**route, "plan": {"success": True, "approach": None}}, 0.0),  # no approach was found
        "older.json": (route, 0.0),  # written before approaches
    }
    for name, (data, leg) in files.items():
        (tmp_path / name).write_text(json.dumps(data))
        _, term, _ = _command(1, path_file=str(tmp_path / name))
        assert term.planned_route.final_leg_m == leg and term.followers[0].stops_at_line == (leg > 0.0), name
        assert term.person_xy.tolist() == [7.3, 0.0] and abs(term.path_length - 6.0) < 1e-9
    # without an approach in the file the configured final leg stays
    _, term, _ = _command(1, path_file=str(tmp_path / "older.json"), final_leg_m=1.5)
    assert term.planned_route.final_leg_m == 1.5


def test_robot_profiles():
    from drone_lab.teaming.robots import ROBOTS, quadruped_lab_dir

    assert list(ROBOTS) == ["custom_rubble", "custom", "go2"]  # the first one is the script's default
    custom, rubble, go2 = ROBOTS["custom"], ROBOTS["custom_rubble"], ROBOTS["go2"]
    assert (custom.task, custom.physics) == (RESCUE_QUAD, "isaacsim_physx")
    assert (rubble.task, rubble.physics) == (RESCUE_RUBBLE, "isaacsim_physx")
    assert (go2.task, go2.physics) == (RESCUE_GO2, "newton_mjwarp")
    # the first policy is a release asset (scripts/download_assets.sh), not a file of the repository: only its place
    assert Path(custom.checkpoint) == quadruped_lab_dir() / "checkpoints_2x" / "height_scanner_model_rslrl5.pt"
    assert Path(rubble.checkpoint) == quadruped_lab_dir() / "checkpoints" / "walk_rubble.pt"
    assert Path(rubble.level_checkpoint) == quadruped_lab_dir() / "checkpoints" / "walk_flat.pt"
    assert custom.level_checkpoint == go2.level_checkpoint == ""  # one policy everywhere
    # both custom-quadruped policies walk at the same speed with the same limits, except that the rubble policy may
    # climb steeper ground
    assert replace(rubble.traversability, max_climb_deg=None) == replace(custom.traversability, max_climb_deg=None)
    tc, tr = custom.traversability, rubble.traversability
    assert tc.max_climb_deg < tr.max_climb_deg < tr.max_slope_deg
    assert (rubble.cruise_speed, rubble.lookahead_m, rubble.camera_scale) == (
        custom.cruise_speed,
        custom.lookahead_m,
        custom.camera_scale,
    )
    # only the robot that was walked with a final approach ends its route in one unless asked
    assert (rubble.stand_off_m, custom.stand_off_m, go2.stand_off_m) == (1.0, 0.0, 0.0)
    # the custom quadruped is larger than a Go2 (0.89 m x 0.47 m): it needs more room and fits its plane to its body
    tc, tg = custom.traversability, go2.traversability
    assert tc.robot_radius_m > tg.robot_radius_m and tc.footprint_radius_m > tg.footprint_radius_m
    assert tc.max_slope_deg >= tg.max_slope_deg and tc.max_step_m >= tg.max_step_m
    assert custom.camera_scale > go2.camera_scale == 1.0


def test_default_route_on_the_ground_truth():
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    from drone_lab.tasks.rescue.rescue_env_cfg import DEFAULT_GOAL_XY, DEFAULT_START_XY
    from drone_lab.teaming.inputs import ground_truth_elevation
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.traversability import Footprint, compute_traversability

    z, grid, _ = ground_truth_elevation(0.25)
    person = Footprint(*DEFAULT_GOAL_XY, 1.0, "person")
    t = compute_traversability(z, grid, footprints=[person])
    plan = plan_path(t, DEFAULT_START_XY, DEFAULT_GOAL_XY)
    straight = float(np.hypot(*(np.subtract(DEFAULT_GOAL_XY, DEFAULT_START_XY))))
    assert plan.success, plan.message
    assert 15.0 <= straight <= 25.0 and straight < plan.length_m < 35.0
    assert np.all(np.isfinite(t.sample(t.cost, plan.path_xy)))
    # mixed terrain: the route leaves the flat ground (crater rim) but stays within the robot's limits
    slope = t.sample(t.slope_deg, plan.path_xy)
    assert slope.max() > 5.0 and slope.max() <= t.cfg.max_slope_deg
    assert t.sample(t.step, plan.path_xy).max() <= t.cfg.max_step_m
