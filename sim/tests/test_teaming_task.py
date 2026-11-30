"""The rescue tasks and the finale script (no simulator).

* the rescue tasks keep the policy interface of the velocity task their checkpoint was trained on (custom quadruped:
  ``Isaac-Velocity-Rough-Custom-Quad-v0``, and ``Isaac-Velocity-Rubble-Custom-Quad-v0`` for its rubble policy; Go2:
  ``Isaac-Velocity-Rough-UnitreeGo2``), on the survey terrain with the path-following command and deterministic
  events; the custom quadruped walks the dressed SAR site on Isaac Sim PhysX with the 2.x execution settings;
* the site's textured terrain stays a plain collider (the textures move to a render-only copy of the mesh);
* the robot's own range sensor (only when asked for): on the height scanner's body, cast against the terrain and
  every object of the site, one target per object (a tree's trunk), the policy's inputs untouched;
* the path-following command on a stand-in environment: without new routes it commands what plain followers on the
  planned route would; a new route per env, a pose source for the followers, respawns on the env's own route and
  new episodes on the planned one; final legs: the robot stops at the line across the leg's end, a new route keeps
  its leg through a fall, a route file gives the leg of its approach;
* the robot profiles; the default plan; the script's CPU plan mode on the ground truth, a drone_lab survey map and a
  drone_gcs mission report;
* the final approach (``--standoff``: not given, 1 m for the default robot and 0 for the other two and on a tour):
  plan mode on the ground truth of site 2 (a straight leg to a stop 1 m from the person, facing them; with
  ``--standoff 0`` the route to the free cell nearest them) and of site 0 (no stop passes its rules: the route of
  ``--standoff 0``; nor is one planned to a goal without a footprint); the script's walk with the simulator replaced
  by kinematic robots under the task's own command (the planned leg reaches the command, the robots stop at the line
  across it, every robot's summary measures its stop as ``walk.csv`` gives it, every key of before kept; with
  ``--standoff 0`` no leg and no line); the leg and the new routes of a robot that maps on its own; the outline a stop
  is measured against, and rows without a pose.

Needs env_isaaclab (Isaac Lab configs, no simulator): ``CUDA_VISIBLE_DEVICES= python tests/test_teaming_task.py``.
Skipped elsewhere.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from _runner import main_for, require

RESCUE_GO2 = "DroneLab-Rescue-Go2-v0"
BASE_GO2 = "Isaac-Velocity-Rough-UnitreeGo2"
RESCUE_QUAD = "DroneLab-Rescue-CustomQuad-v0"
BASE_QUAD = "Isaac-Velocity-Rough-Custom-Quad-v0"
RESCUE_RUBBLE = "DroneLab-Rescue-CustomQuad-Rubble-v0"
BASE_RUBBLE = "Isaac-Velocity-Rubble-Custom-Quad-v0"
RUBBLE_CFG = "quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg"
"""The rubble task's module: an installed ``quadruped_lab`` from before the rubble task has none (its tests skip)."""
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
PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = str(PROJECT / "scripts" / "rescue_finale.py")


def _parse(task, overrides=()):
    require("isaaclab_tasks")
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401

    if task in (RESCUE_QUAD, BASE_QUAD, RESCUE_RUBBLE, BASE_RUBBLE):
        require("quadruped_lab")
        import quadruped_lab.tasks  # noqa: F401  (registers the custom quadruped's velocity tasks)
    if task in (RESCUE_RUBBLE, BASE_RUBBLE):
        require(RUBBLE_CFG)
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
    """Survey terrain, path-following command, deterministic events, rescue terminations, intact play mode."""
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


def test_rescue_task_registrations():
    require("isaaclab_tasks")
    import gymnasium as gym

    import drone_lab.tasks  # noqa: F401

    for rescue, entry, base_agent in (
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
    ):
        spec = gym.spec(rescue)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert spec.kwargs["env_cfg_entry_point"] == entry
        # the base task's runner, so `isaaclab play --task <rescue> --checkpoint <its checkpoint>` works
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
        try:
            _parse(RESCUE_QUAD, [f"physics={backend}"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"physics={backend} must not resolve")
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
    import re

    require("isaaclab_tasks")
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
    require("torch")
    starts, directions = sensor.pattern_cfg.func(sensor.pattern_cfg, "cpu")
    assert directions.shape == (24 * 240, 3) and float(starts.abs().max()) == 0.0
    elevation = np.degrees(np.arcsin(directions[:, 2].numpy()))
    assert np.isclose(elevation.min(), -40.0, atol=1e-4) and np.isclose(elevation.max(), 10.0, atol=1e-4)
    # the plain terrain: the terrain only
    plain = _parse(RESCUE_QUAD)
    add_mapping_sensor(plain)
    assert getattr(plain.scene, MAPPING_SENSOR).mesh_prim_paths == ["/World/ground"]


def test_custom_quad_rubble_rescue_task_keeps_its_policy_interface_on_physx():
    """The rubble policy walks the site of the 2.x policy: same rescue MDP and physics, its own robot and runner."""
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
        try:
            _parse(RESCUE_RUBBLE, [f"physics={backend}"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"physics={backend} must not resolve")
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
    require("isaaclab_tasks")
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
    from drone_lab.sar.scenario import pose_quaternion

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
    """The ground-material subsets move to a render-only copy; the collider keeps its geometry and physics material."""
    require("isaaclab")
    require("pxr")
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
    """Just enough of an Isaac Lab env for the path-following command and the reset event (no simulator)."""

    def __init__(self, n: int):
        from types import SimpleNamespace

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
    """The path-following command on a stand-in env of ``n`` robots: on ``path`` (default: a gentle 10 m curve on
    flat ground), or on the route the other config fields give it (``path_file``)."""
    require("isaaclab")
    require("torch")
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
        try:
            term.set_route(1, bad, np.zeros(3))
        except ValueError:
            pass
        else:
            raise AssertionError("a route of one point, or with the wrong number of heights, must be refused")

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
    env, term, path = _command(2)  # skips without Isaac Lab or torch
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
    env, term, path = _command(2)  # skips without Isaac Lab or torch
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
    """Put the robots down at ``(xs[:, k], ys)`` for one step ``k`` after another (``xs``: robots x steps), facing
    +x, and step the command at each."""
    for x in np.asarray(xs, dtype=float).T:
        env.place(np.column_stack([x, ys]), np.zeros(len(ys)))
        term.compute(0.02)


def test_path_follow_command_stops_at_the_line_across_a_final_leg():
    straight = np.column_stack([np.linspace(0.0, 6.0, 61), np.zeros(61)])
    env, term, _ = _command(2, straight, final_leg_m=2.0)  # skips without Isaac Lab or torch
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
    env, term, path = _command(2)  # the planned route has no final leg; skips without Isaac Lab or torch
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


def test_a_route_file_gives_the_final_leg_of_its_approach():
    straight = np.column_stack([np.linspace(0.0, 6.0, 61), np.zeros(61)])
    route = {"path_xy": straight.tolist(), "path_z": [0.0] * 61, "person_xy": [7.3, 0.0]}
    files = {
        "plan.json": ({**route, "plan": {"success": True, "approach": {"leg_m": 2.0}}}, 2.0),  # a finale's plan
        "own.json": ({**route, "approach": {"leg_m": 2.5}}, 2.5),  # a route file's own approach
        "fallback.json": ({**route, "plan": {"success": True, "approach": None}}, 0.0),  # no approach was found
        "older.json": (route, 0.0),  # written before approaches
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, (data, leg) in files.items():
            (Path(tmp) / name).write_text(json.dumps(data))
            _, term, _ = _command(1, path_file=str(Path(tmp) / name))  # skips without Isaac Lab or torch
            assert term.planned_route.final_leg_m == leg and term.followers[0].stops_at_line == (leg > 0.0), name
            assert term.person_xy.tolist() == [7.3, 0.0] and abs(term.path_length - 6.0) < 1e-9
        # without an approach in the file the configured final leg stays
        _, term, _ = _command(1, path_file=str(Path(tmp) / "older.json"), final_leg_m=1.5)
        assert term.planned_route.final_leg_m == 1.5


def test_robot_profiles():
    from drone_lab.teaming.robots import ROBOTS, quadruped_lab_dir

    assert list(ROBOTS) == ["custom_rubble", "custom", "go2"]  # the first one is the script's default
    custom, rubble, go2 = ROBOTS["custom"], ROBOTS["custom_rubble"], ROBOTS["go2"]
    assert (custom.task, custom.physics) == (RESCUE_QUAD, "isaacsim_physx")
    assert (rubble.task, rubble.physics) == (RESCUE_RUBBLE, "isaacsim_physx")
    assert (go2.task, go2.physics) == (RESCUE_GO2, "newton_mjwarp")
    # both policies are release assets (scripts/download_assets.sh), not files of the repository: only their places
    assert Path(custom.checkpoint) == quadruped_lab_dir() / "checkpoints_2x" / "height_scanner_model_rslrl5.pt"
    assert Path(rubble.checkpoint) == quadruped_lab_dir() / "checkpoints" / "rubble_policy.pt"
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
    require("isaaclab")
    require("trimesh")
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


def _cli(out: Path, *args: str) -> tuple[subprocess.CompletedProcess, dict | None]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(
        [sys.executable, SCRIPT, "--plan_only", "--out", str(out), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=str(PROJECT),
    )
    plan = json.loads((out / "plan.json").read_text()) if (out / "plan.json").is_file() else None
    return r, plan


def test_rescue_finale_plan_only_cli():
    """Default: the custom quadruped (its rubble policy) on the ground truth of SAR site 0 goes to a lying person
    15-25 m from the landing pad, down into the crater, where no stop of the final approach passes its rules: the
    route of ``--standoff 0``; the Go2 on the plain terrain still plans to a standing person on the hill."""
    require("isaaclab")
    require("trimesh")
    from drone_lab.teaming.robots import ROBOTS

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "default"
        r, plan = _cli(out)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert plan["robot"] == "custom_rubble" and plan["map_mode"] == "ground_truth" and plan["sar_seed"] == 0
        assert plan["traversability_cfg"] == ROBOTS["custom_rubble"].traversability.to_dict()
        assert plan["start_xy"] == [-23.0, -18.0]  # the landing pad
        goal = plan["goal_pin"]
        assert goal["class"] == "person" and goal["pose"].startswith("lying")
        assert 15.0 <= np.hypot(goal["x"] + 23.0, goal["y"] + 18.0) <= 25.0
        assert plan["plan"]["success"] and plan["goal_check"] is None  # the pins are the truth here
        assert min(plan["path_z"]) < -1.0 and plan["plan"]["goal_snap_m"] < 2.0  # down on the crater floor
        assert len(plan["path_xy"]) == len(plan["path_z"]) > 100
        assert (out / "plan.png").stat().st_size > 50_000 and (out / "traversability.npz").is_file()
        assert not (out / "summary.json").exists()  # no walk in plan-only mode
        # this robot's route ends in a final approach by default (--standoff 1), but every stop within 2.5 m of
        # person_08 lies on ground steeper than 17 deg: no approach
        assert plan["plan"]["approach"] is None and plan["approach_cfg"]["stand_off_m"] == 1.0
        assert "approach: no stop 1 m or more from the person's footprint and within 2.25 m of their centre" in r.stdout

        # and the route is the one of --standoff 0 (the free cell nearest the person), point for point
        r, nearest = _cli(Path(tmp) / "standoff0", "--standoff", "0")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert nearest["goal_pin"] == goal and nearest["plan"]["approach"] is None and nearest["approach_cfg"] is None
        assert "approach:" not in r.stdout
        assert nearest["path_xy"] == plan["path_xy"] and nearest["plan"] == plan["plan"]

        # the approach ends next to a person: back to the landing pad from the border, no approach is planned at all
        r, pad = _cli(Path(tmp) / "pad", "--goal_pin", "landing_pad_00", "--start", "0", "-22")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert pad["goal_pin"]["class"] == "landing_pad" and pad["plan"]["success"] and pad["plan"]["length_m"] > 20.0
        assert pad["plan"]["approach"] is None and pad["approach_cfg"] is None and "approach:" not in r.stdout

        # the Go2 was not walked with a final approach: it stops at the free cell nearest the person unless asked
        out = Path(tmp) / "go2"
        r, plan = _cli(out, "--robot", "go2", "--plain_terrain", "--goal", "-16", "5", "--person_pose", "standing")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert plan["robot"] == "go2" and plan["sar_seed"] is None and plan["pins_source"] == "none"
        assert plan["plan"]["success"] and plan["person_xy"] == [-16.0, 5.0]
        assert plan["traversability_cfg"] == ROBOTS["go2"].traversability.to_dict()
        assert plan["approach_cfg"] is None and "approach:" not in r.stdout


def test_rescue_finale_cli_plans_the_final_approach():
    """The default (``--standoff 1``, given or not) on the ground truth of site 2: the route to its default person
    (person_04, sitting) ends in a straight 2 m leg to a stop 1 m from the person's outline, facing their centre; with
    ``--standoff 0`` the route to the same person stops at the free cell nearest them, closer to their outline."""
    require("isaaclab")
    require("trimesh")
    from drone_lab.teaming.outcome import outline_distance
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.traversability import compute_traversability

    with tempfile.TemporaryDirectory() as tmp:
        r, plan = _cli(Path(tmp) / "approach", "--sar_seed", "2")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        a, goal = plan["plan"]["approach"], plan["goal_pin"]
        assert a is not None and a["flaws"] == [] and a["leg_m"] == 2.0 and "approach: stops 1.00 m" in r.stdout
        assert plan["approach_cfg"]["stand_off_m"] == 1.0 and goal["class"] == "person" and goal["pose"]
        path, stop = np.array(plan["path_xy"]), np.array(a["stop_xy"])
        centre, outline = np.array([goal["x"], goal["y"]]), np.array(goal["footprint_xy"])
        assert np.allclose(path[-1], stop, atol=1e-4) and abs(outline_distance(stop, outline)[0] - 1.0) < 0.01
        # the last 2 m of the route are straight, along the heading at the stop, which looks at the person's centre
        heading = np.array([np.cos(a["yaw"]), np.sin(a["yaw"])])
        assert heading @ (centre - stop) / np.linalg.norm(centre - stop) > np.cos(np.radians(0.5))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        leg = path[s >= s[-1] - a["leg_m"] - 1e-6]
        assert len(leg) >= 20 and np.abs((leg - stop) @ np.array([-heading[1], heading[0]])).max() < 1e-3
        assert np.allclose(leg[0], a["leg_start_xy"], atol=0.01)

        # naming the default plans the same, down to the last number
        r, named = _cli(Path(tmp) / "named", "--sar_seed", "2", "--standoff", "1")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert {**named, "created": None} == {**plan, "created": None}

        r, nearest = _cli(Path(tmp) / "nearest", "--sar_seed", "2", "--standoff", "0")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert nearest["goal_pin"]["id"] == goal["id"] and nearest["plan"]["approach"] is None
        assert nearest["approach_cfg"] is None and "approach:" not in r.stdout
        assert outline_distance(np.array(nearest["path_xy"][-1]), outline)[0] < 0.9
        # it is plan_path's route to the person's centre on the script's own map
        mod = _load_finale("--sar_seed", "2", "--standoff", "0")
        site = mod.load_map_and_pins()
        pin = next(p for p in site["pins"] if p.id == goal["id"])
        tmap = compute_traversability(
            site["z"],
            site["grid"],
            mod.traversability_cfg(mod.robot_profile()),
            footprints=mod.goal_footprints(site["pins"], [pin]),
            obstacles=site["obstacles"],
        )
        direct = plan_path(tmap, site["start"], pin.xy, max_goal_snap_m=2.5)
        assert nearest["path_xy"] == np.round(direct.path_xy, 4).tolist()
        assert nearest["plan"] == json.loads(json.dumps(direct.to_dict()))


# ------------------------------------------------------------------------------- the walk, without a simulator
STOP_KEYS = (
    "stand_off_m",
    "closing_m",
    "body_gap_min_m",
    "facing_error_deg",
    "hold_drift_m",
    "top_speed_mps",
    "steep_yaw_rate_max",
)
"""What a walk's summary measures of each robot's stop next to the person (``outcome.approach_walk_metrics``)."""


def _load_finale(*argv: str):
    """``scripts/rescue_finale.py`` as a module, its command line ``argv`` (nothing runs until ``main()``)."""
    import importlib.util

    old = sys.argv
    sys.argv = ["rescue_finale.py", *argv]
    try:
        spec = importlib.util.spec_from_file_location("rescue_finale_offline", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old
    return mod


class _WalkEnv:
    """The rescue env as far as ``rescue_finale.walk`` uses it, without a simulator: the task's own path-following
    command (as the script configured it) drives kinematic robots that do what it commands after a velocity lag
    (``_world.Walker``), side by side 0.2 m apart at the start of the route. No step ends in a fall or a time-out."""

    def __init__(self, env_cfg):
        from types import SimpleNamespace

        import torch

        from drone_lab.tasks.rescue.mdp.commands import PathFollowCommand

        class FlatGroundCommand(PathFollowCommand):
            def terrain_height(self, xy):
                return np.zeros(len(np.asarray(xy, dtype=float).reshape(-1, 2)))

        n = self.num_envs = env_cfg.scene.num_envs
        self.device = "cpu"
        self.step_dt = env_cfg.sim.dt * env_cfg.decimation
        self.unwrapped = self
        data = SimpleNamespace(
            **{k: SimpleNamespace(torch=torch.zeros(n, 3)) for k in ("root_pos_w", "root_lin_vel_b", "root_ang_vel_b")},
            heading_w=SimpleNamespace(torch=torch.zeros(n)),
        )
        self.robot = SimpleNamespace(cfg=SimpleNamespace(init_state=SimpleNamespace(pos=(0.0, 0.0, 0.7))), data=data)
        self.scene = {"robot": self.robot}
        registry = SimpleNamespace(clear_debug_vis_callback=lambda term: None, add_debug_vis_callback=lambda t: None)
        self.sim = SimpleNamespace(vis_marker_registry=registry)
        self.termination_manager = SimpleNamespace(active_terms=[], terminated=torch.zeros(n, dtype=torch.bool))
        env_cfg.commands.base_velocity.debug_vis = False
        self.term = FlatGroundCommand(env_cfg.commands.base_velocity, self)
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)
        self.walkers = []
        self.closed = False

    def _publish(self):
        import torch

        d = self.robot.data
        d.root_pos_w.torch[:] = torch.tensor([[*w.xy, 0.7] for w in self.walkers])
        d.heading_w.torch[:] = torch.tensor([w.yaw for w in self.walkers])
        d.root_lin_vel_b.torch[:] = torch.tensor([[w.velocity[0], w.velocity[1], 0.0] for w in self.walkers])
        d.root_ang_vel_b.torch[:] = torch.tensor([[0.0, 0.0, w.velocity[2]] for w in self.walkers])

    def _obs(self):
        import torch

        return {"policy": torch.zeros(self.num_envs, 1)}

    def reset(self):
        from _world import Walker

        x, y, _, yaw = self.term.route_pose(0.0)
        side = np.array([-np.sin(yaw), np.cos(yaw)])
        self.walkers = [Walker(np.array([x, y]) + 0.2 * (k - 0.5) * side, yaw) for k in range(self.num_envs)]
        self._publish()
        self.term.reset()
        return self._obs(), {}

    def step(self, actions):
        import torch

        for w, command in zip(self.walkers, self.term.command.numpy().astype(float), strict=True):
            w.step(tuple(command), self.step_dt)
        self._publish()
        self.term.compute(self.step_dt)  # as in the env: the command follows the robots after the physics
        none = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._obs(), torch.zeros(self.num_envs), none, none.clone(), {}

    def close(self):
        self.closed = True


def _walk_offline(mod) -> list[_WalkEnv]:
    """Run ``mod.main()`` (a loaded rescue_finale) with :class:`_WalkEnv` in place of the simulator; returns the envs
    it made."""
    import contextlib

    import gymnasium
    import torch

    envs: list[_WalkEnv] = []

    @contextlib.contextmanager
    def no_app(env_cfg, args):
        yield None

    def make(task, cfg=None, **kwargs):
        envs.append(_WalkEnv(cfg))
        return envs[-1]

    saved = (mod.launch_simulation, mod.load_policy, gymnasium.make)
    mod.launch_simulation = no_app
    mod.load_policy = lambda checkpoint, env, device, task: (lambda obs: torch.zeros(obs.shape[0], 12), "stand-in")
    gymnasium.make = make
    try:
        assert mod.main() == 0
    finally:
        mod.launch_simulation, mod.load_policy, gymnasium.make = saved
    return envs


def _walk_requirements():
    for module in ("isaaclab.app", "isaaclab_tasks", "gymnasium", "torch", "trimesh", RUBBLE_CFG):
        require(module)


def test_rescue_finale_stops_a_metre_from_the_person_unless_told_otherwise():
    """``--standoff`` not given is the robot's own stop: 1 m for the default robot (the settings of ``--standoff 1``),
    the free cell nearest the person for the two robots that were not walked with a final approach. A tour keeps its
    own stops (0), and a stand-off given with a tour stays as given (``build_tour`` refuses it)."""
    require("isaaclab.app")
    from drone_lab.teaming.approach import ApproachCfg
    from drone_lab.teaming.robots import ROBOTS

    default = _load_finale()
    assert default.args_cli.robot == "custom_rubble" and ROBOTS["custom_rubble"].stand_off_m == 1.0
    assert default.args_cli.standoff == 1.0 and default.args_cli.tour is None
    assert default.approach_settings() == _load_finale("--standoff", "1").approach_settings() == ApproachCfg()
    assert ApproachCfg().stand_off_m == 1.0 and _load_finale("--standoff", "0.5").approach_settings().stand_off_m == 0.5
    for robot in ("custom", "go2"):
        mod = _load_finale("--robot", robot)
        assert ROBOTS[robot].stand_off_m == 0.0 and mod.args_cli.standoff == 0.0 and mod.approach_settings() is None
        assert _load_finale("--robot", robot, "--standoff", "1").approach_settings() == ApproachCfg()
    for argv in (("--standoff", "0"), ("--tour",), ("--tour", "3"), ("--tour", "--standoff", "0")):
        mod = _load_finale(*argv)
        assert mod.args_cli.standoff == 0.0 and mod.approach_settings() is None, argv
    assert _load_finale("--tour", "--standoff", "1").args_cli.standoff == 1.0
    # the legs follow the walk's look-ahead: the follower stops at the line across a leg at least that long
    wide = _load_finale("--lookahead", "1.0").approach_settings()
    assert (wide.stand_off_m, wide.lookahead_m, wide.leg_min_m, wide.leg_m) == (1.0, 1.0, 1.0, 2.2)
    # summary.txt tells a stop that was asked for and not found from one that was not asked for
    none = "  approach         : none, the route ends at the free cell nearest the person"
    asked = "  approach         : none, no stop 1 m or more from the person's footprint passes the rules: the planned "
    assert default.stop_lines({"approach": None, "approach_cfg": ApproachCfg().to_dict()}) == [
        asked + "route ends at the free cell nearest them"
    ]
    assert default.stop_lines({"approach": None, "approach_cfg": None}) == [none]
    assert default.stop_lines({"approach": None}) == [none]  # a summary written before the key


def test_rescue_finale_walk_measures_the_stop_next_to_the_person():
    """The walk of ``--sar_seed 2`` (the default stop: ``--standoff 1``) with two robots, the simulator replaced by
    :class:`_WalkEnv`: the command gets the planned leg and the robots stop at the line across its end; every robot's
    summary measures its stop against the real person (person_04's outline and centre), the same numbers as from
    ``walk.csv``, with every key of before kept; the summary has the planned approach, and ``summary.txt`` the
    stops."""
    _walk_requirements()
    from drone_lab.teaming.outcome import approach_walk_metrics

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "walk"
        mod = _load_finale("--sar_seed", "2", "--num_envs", "2", "--out", str(out))
        (env,) = _walk_offline(mod)
        plan = json.loads((out / "plan.json").read_text())
        summary_text = (out / "summary.json").read_text()
        s = json.loads(summary_text)
        approach = plan["plan"]["approach"]
        assert env.closed and approach is not None and s["approach"] == approach
        assert s["approach_cfg"] == plan["approach_cfg"] and s["approach_cfg"]["stand_off_m"] == 1.0
        assert env.term.planned_route.final_leg_m == approach["leg_m"] == 2.0
        assert all(f.stops_at_line for f in env.term.followers)
        assert (s["robots"], s["arrivals"], s["strict_successes"]) == (2, 2, 2) and "NaN" not in summary_text
        before = [  # every key of a robot's summary from before the stops were measured, in their order
            "env", "success", "arrived", "strict_success", "strict_failure", "hold_completed", "falls_after_arrival",
            "success_distance_m", "outcome", "time_s", "walked_length_m", "falls", "fall_events",
            "final_distance_to_person_m", "final_distance_to_goal_m", "final_distance_to_true_person_m", "progress_m",
            "cross_track_mean_m", "cross_track_max_m", "mean_speed_mps", "min_clearance_m", "closest_object",
            "closest_object_m", "objects_touched",
        ]  # fmt: skip
        assert all(list(e) == [*before, *STOP_KEYS] for e in s["envs"])
        assert all(s[k] == s["envs"][0][k] for k in (*before, *STOP_KEYS))  # robot 0 at the top, as before
        # stopped a few centimetres short of the line, 1 m from the outline, facing the person's centre
        goal = plan["goal_pin"]
        for e in s["envs"]:
            assert 1.0 < e["stand_off_m"] < 1.1 and e["facing_error_deg"] < 3.0 and 0.0 <= e["closing_m"] < 0.06, e
            assert e["body_gap_min_m"] > 0.4 and e["top_speed_mps"] < 0.75 and e["hold_drift_m"] < 0.06
        # the same from walk.csv (positions to 0.1 mm), the person's outline and the planning map's slope
        rows = np.genfromtxt(out / "walk.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
        layers = np.load(out / "traversability.npz")
        x0, y0, res, nx, ny = layers["grid"]
        outline, centre = np.array(goal["footprint_xy"]), [goal["x"], goal["y"]]
        for e in s["envs"]:
            r = rows[rows["env"] == e["env"]]
            ix = np.clip(((r["x"] - x0) / res).astype(int), 0, int(nx) - 1)
            iy = np.clip(((r["y"] - y0) / res).astype(int), 0, int(ny) - 1)
            m = approach_walk_metrics(
                r["t"], np.column_stack([r["x"], r["y"]]), r["yaw"], np.hypot(r["vx_b"], r["vy_b"]), r["cmd_wz"],
                layers["slope_deg"][iy, ix], e["time_s"], r["t"][-1], outline, centre,
            )  # fmt: skip
            for k in STOP_KEYS:
                assert abs(m[k] - e[k]) < (0.05 if k == "facing_error_deg" else 2e-3), (k, m[k], e[k])
        text = (out / "summary.txt").read_text()
        assert "approach         : a 2.0 m straight leg to a stop 1.00 m from the person's footprint" in text
        assert f"next to person   : stand-off {s['stand_off_m']:.2f} m from their outline" in text
        assert "stops            : stand-off 1.0" in text and "(2 robots)" in text


def test_rescue_finale_walk_with_standoff_0_stops_at_the_free_cell_nearest_the_person():
    """The walk of ``--sar_seed 2 --standoff 0`` (what every leg of a tour walks with): the route to the free cell
    nearest the person, no leg for the command, the robot stops within the circle around the route's end wherever it
    came from, not at a line facing the person; the summary says there is no approach and still measures the stop."""
    _walk_requirements()
    from drone_lab.teaming.outcome import outline_distance

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "walk"
        (env,) = _walk_offline(_load_finale("--sar_seed", "2", "--standoff", "0", "--out", str(out)))
        plan = json.loads((out / "plan.json").read_text())
        s = json.loads((out / "summary.json").read_text())
        assert env.closed and plan["plan"]["approach"] is None and plan["approach_cfg"] is None
        assert "approach" in s and s["approach"] is None and s["approach_cfg"] is None
        assert env.term.planned_route.final_leg_m == 0.0 and not any(f.stops_at_line for f in env.term.followers)
        assert (s["robots"], s["arrivals"], s["strict_successes"]) == (1, 1, 1)
        # the route ends 0.77 m from person_04's outline; the robot stops up to 0.35 m short of its end
        planned = outline_distance(np.array(plan["path_xy"][-1]), np.array(plan["goal_pin"]["footprint_xy"]))[0]
        assert all(k in s for k in STOP_KEYS) and planned < 0.9 and planned < s["stand_off_m"] < planned + 0.35
        assert 0.05 < s["final_distance_to_goal_m"] <= 0.35 and s["facing_error_deg"] > 3.0
        text = (out / "summary.txt").read_text()
        assert "approach         : none, the route ends at the free cell nearest the person" in text
        assert f"next to person   : stand-off {s['stand_off_m']:.2f} m from their outline" in text


def test_rescue_finale_walk_says_when_no_stop_passed():
    """The default walk on site 0, where a stop was looked for and none passes: the route to the free cell nearest
    the person and no leg, and the summary keeps what was asked for, which ``summary.txt`` tells from a walk that
    asked for no approach."""
    _walk_requirements()

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "walk"
        (env,) = _walk_offline(_load_finale("--out", str(out)))
        plan = json.loads((out / "plan.json").read_text())
        s = json.loads((out / "summary.json").read_text())
        assert env.closed and plan["plan"]["approach"] is None and s["approach"] is None
        assert s["approach_cfg"] == plan["approach_cfg"] and s["approach_cfg"]["stand_off_m"] == 1.0
        assert env.term.planned_route.final_leg_m == 0.0 and not any(f.stops_at_line for f in env.term.followers)
        text = (out / "summary.txt").read_text()
        assert "approach         : none, no stop 1 m or more from the person's footprint passes the rules" in text


def test_rescue_finale_walk_plans_its_legs_for_the_look_ahead():
    """``--lookahead 1.0`` on site 8, whose default route ends in a 0.8 m leg: the follower takes a leg only from its
    look-ahead up, so the leg is planned at least that long, and the robot stops at the line across it."""
    _walk_requirements()

    with tempfile.TemporaryDirectory() as tmp:
        short = _load_finale("--sar_seed", "8", "--plan_only", "--out", str(Path(tmp) / "short"))
        assert short.main() == 0
        assert json.loads((Path(tmp) / "short" / "plan.json").read_text())["plan"]["approach"]["leg_m"] == 0.8
        out = Path(tmp) / "walk"
        (env,) = _walk_offline(_load_finale("--sar_seed", "8", "--lookahead", "1.0", "--out", str(out)))
        plan = json.loads((out / "plan.json").read_text())
        s = json.loads((out / "summary.json").read_text())
        leg = plan["plan"]["approach"]["leg_m"]
        assert plan["approach_cfg"]["lookahead_m"] == plan["approach_cfg"]["leg_min_m"] == 1.0 and leg >= 1.0
        assert env.term.planned_route.final_leg_m == leg and all(f.cfg.lookahead_m == 1.0 for f in env.term.followers)
        assert all(f.stops_at_line for f in env.term.followers) and s["strict_successes"] == 1


def _approach_world():
    """A person lying on the back along x at (16, 6) on 20 m x 12 m of flat ground, their footprint, the route the
    custom quadruped plans to a stop 1 m from them, and the planning inputs: ``(grid, elevation, traversability
    settings, footprint, plan)``."""
    import math

    from _world import World, flat

    from drone_lab.mapping import GridSpec
    from drone_lab.teaming.approach import plan_approach
    from drone_lab.teaming.robots import ROBOTS
    from drone_lab.teaming.traversability import Footprint, compute_traversability

    grid = GridSpec(0.0, 0.0, 0.25, 80, 48)
    corners = ((15.1, 5.7), (16.9, 5.7), (16.9, 6.3), (15.1, 6.3))
    person = Footprint(16.0, 6.0, math.hypot(0.9, 0.3), "person", polygon=corners)
    tcfg = ROBOTS["custom_rubble"].traversability
    z = World(flat).drone_map(grid)
    plan = plan_approach(compute_traversability(z, grid, tcfg, [person]), (2.0, 6.0), person)
    assert plan.approach is not None, plan.message
    return grid, z, tcfg, person, plan


def test_rescue_finale_hands_the_final_leg_to_the_command_and_to_new_routes():
    """With an approach, the path-following command gets the planned leg (none without one), and so does the
    replanner of a robot that maps on its own (``--replan``), which plans nothing on it. The robot plans its new
    routes with plan_approach to the same footprint, face and settings: with a box on the route 5 m ahead, its new
    route goes round the box to a stop 1 m from the person, and the leg of that route reaches the command with it."""
    _walk_requirements()
    from types import SimpleNamespace

    import torch
    from _world import World, flat

    from drone_lab.tasks.rescue.rescue_env_cfg import MAPPING_SENSOR
    from drone_lab.teaming.approach import footprint_distance, plan_approach
    from drone_lab.teaming.inputs import Pin
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.traversability import compute_traversability

    mod = _load_finale("--replan")  # the default stop: --standoff 1
    grid, z, tcfg, person, plan = _approach_world()
    tmap = compute_traversability(z, grid, tcfg, [person])
    pin = Pin("person_00", "person", person.x, person.y, pose="lying_back")
    today = plan_path(tmap, (2.0, 6.0), pin.xy, max_goal_snap_m=2.5)
    for planned, leg in ((plan, plan.approach.leg_m), (today, 0.0)):
        env_cfg = _parse(RESCUE_RUBBLE)
        ctx = {"plan": planned, "tmap": tmap, "goal_pin": pin, "site_objects": []}
        mod.configure_env(env_cfg, ctx, mod.robot_profile(), 60.0)
        assert env_cfg.commands.base_velocity.final_leg_m == leg

    ctx = {
        "plan": plan, "tmap": tmap, "elevation": z, "traversability_cfg": tcfg, "footprints": [person],
        "obstacles": None, "goal_pin": pin, "goal_footprint": person, "approach_cfg": mod.approach_settings(),
    }  # fmt: skip
    plan_fn = mod.new_route_planner(ctx)
    cfg = ctx["approach_cfg"]
    same = plan_approach(tmap, (4.0, 7.0), person, cfg=cfg, max_goal_snap_m=2.5, max_start_snap_m=2.0)
    assert cfg.stand_off_m == 1.0 and plan_fn(tmap, np.array([4.0, 7.0])).to_dict() == same.to_dict()
    assert mod.new_route_planner({**ctx, "approach_cfg": None}) is None
    assert _load_finale("--standoff", "0", "--replan").approach_settings() is None  # new routes with A* to the person

    # the robot at the start of the route, its range sensor (the simulator's pattern: 24 rings, a ray every 1.5 deg)
    # seeing a box 5 m ahead on it
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(plan.path_xy, axis=0), axis=1))])
    cx, cy = plan.path_xy[int(np.searchsorted(s, 5.0))]
    world = World(flat, [(cx - 0.5, cx + 0.5, cy - 0.5, cy + 0.5, 0.6)])
    hits = torch.tensor(world.lidar(np.array([*plan.path_xy[0], 0.6]), channels=24, horizontal_step_deg=1.5)[None])
    mapper = SimpleNamespace(
        num_rays=hits.shape[1],
        cfg=SimpleNamespace(mesh_prim_paths=["/World/ground", "/World/box"], max_distance=8.0),
        data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits)),
    )
    base = SimpleNamespace(num_envs=1, step_dt=0.02, scene={MAPPING_SENSOR: mapper})
    sensing, sensor, scanner = mod.start_sensing(ctx, base, None, None)
    replanner = sensing.robots[0].replanner
    assert sensor is mapper and scanner is None and replanner.final_leg_m == plan.approach.leg_m

    class Command:
        """The path-following command's side of a new route."""

        progress_s = np.zeros(1)

        def __init__(self):
            self.routes = []

        def set_route(self, env_id, path_xy, path_z=None, final_leg_m=0.0):
            self.routes.append((env_id, np.asarray(path_xy), final_leg_m))

    term = Command()
    heading = plan.path_xy[5] - plan.path_xy[0]
    pose = np.array([[*plan.path_xy[0], 0.7]]), np.array([np.arctan2(heading[1], heading[0])])
    walking = np.zeros(1, dtype=bool)
    assert mod.feed_sensing(sensing, 0, 0.02, *pose, term, mapper, None, walking) == []  # seen once: not yet
    assert mod.feed_sensing(sensing, 10, 0.22, *pose, term, mapper, None, walking) == [0]
    ((env_id, route, leg),) = term.routes
    assert env_id == 0 and np.array_equal(route, replanner.route_xy) and leg == replanner.final_leg_m >= 0.8
    assert replanner.events[-1].reason == "blocked" and "approach: stops 1.00 m" in replanner.events[-1].message
    assert abs(footprint_distance(person, route[-1:])[0] - 1.0) < 1e-6
    box_gap = np.hypot(np.maximum(np.abs(route[:, 0] - cx) - 0.5, 0.0), np.maximum(np.abs(route[:, 1] - cy) - 0.5, 0.0))
    assert box_gap.min() > 0.3


def test_rescue_finale_measures_each_stop_against_the_real_person():
    """A robot's stop is measured against the outline of the real person it was sent to, even where another person
    stands nearer to it: their exact footprint on a site, the goal's pose-sized circle on the plain terrain. Rows the
    walk logged without a position, a heading or a speed count for none of the measures that need them."""
    _walk_requirements()
    import math

    from drone_lab.teaming.inputs import Pin
    from drone_lab.teaming.outcome import approach_walk_metrics
    from drone_lab.teaming.traversability import compute_traversability

    plain = _load_finale("--plain_terrain", "--person_pose", "standing")
    goal = Pin("goal", "person", 3.0, -2.0)
    circle = plain.person_outline(goal)
    assert circle.shape == (72, 2)
    assert np.allclose(np.linalg.norm(circle - goal.xy, axis=1), plain.PERSON_RADIUS["standing"])
    lying = Pin("goal", "person", 3.0, -2.0, pose="lying_face_up")  # a pose of its own counts first
    assert np.allclose(np.linalg.norm(plain.person_outline(lying) - goal.xy, axis=1), plain.PERSON_RADIUS["lying"])

    mod = _load_finale()
    grid, z, tcfg, person, _ = _approach_world()
    tmap = compute_traversability(z, grid, tcfg, [person])
    pin = Pin("person_00", "person", person.x, person.y, polygon=person.polygon)
    assert np.array_equal(mod.person_outline(pin), np.array(person.polygon))
    # walk.csv's rows (t, env, x, y, z, yaw, vx_b, vy_b, wz_b, the command, progress, cross-track, distances, falls,
    # mode): up x = 16 to 1.2 m short of the person's outline at 0.7 m/s, then a 2 s hold, every 0.25 s
    t = 0.25 * np.arange(30)
    y = np.concatenate([np.linspace(1.0, 4.5, 20), np.full(10, 4.5)])
    speed = np.where(np.arange(30) < 20, 0.7, 0.0)
    rows = [
        (ti, 0, 16.0, yi, 0.7, math.pi / 2, vi, 0.0, 0.0, vi, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0, "track")
        for ti, yi, vi in zip(t, y, speed, strict=True)
    ]  # fmt: skip
    m = mod.stop_metrics(rows, tmap, 4.75, 7.25, pin)
    xy = np.column_stack([np.full(30, 16.0), y])
    slope = tmap.sample(tmap.slope_deg, xy)
    direct = approach_walk_metrics(
        t, xy, np.full(30, math.pi / 2), speed, np.full(30, 0.1), slope, 4.75, 7.25, person.polygon, pin.xy
    )
    assert m == direct and math.isclose(m["stand_off_m"], 1.2) and m["facing_error_deg"] == 0.0
    nan = math.nan
    unknown = [
        (1.1, 0, nan, nan, 0.7, nan, nan, nan, 0.0, 0.7, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0, "track"),
        (7.2, 0, 16.0, 5.5, 0.7, nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, "goal"),
    ]  # fmt: skip
    assert mod.stop_metrics(sorted([*rows, *unknown]), tmap, 4.75, 7.25, pin) == m
    assert mod.stop_metrics(rows, tmap, 4.75, 7.25, None)["stand_off_m"] is None
    # site 9's person_04, marked by a pin 0.3 m off, with person_10 standing 1.34 m from the stop the approach leaves
    # the robot at (1.44 m from person_04's centre): the stop is person_04's
    person_04, person_10 = Pin("person_04", "person", -4.645, -12.445), Pin("person_10", "person", -5.795, -10.367)
    drone_pin = Pin("pin_7", "person", -4.4, -12.6)
    assert mod.sent_to([person_10, person_04], drone_pin) is person_04
    assert mod.nearest_person([person_10, person_04], np.array([-5.882, -11.705])) is person_10
    assert mod.sent_to([], drone_pin) is None


def _perfect_survey_map():
    """The terrain ground truth on the survey grid (40 m area), as a drone survey would map it perfectly."""
    from drone_lab.mapping import GridSpec, ground_truth_map
    from drone_lab.paths import Area
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    grid = GridSpec.for_survey(Area(-20.0, 20.0, -20.0, 20.0), 0.25)
    z, _ = ground_truth_map(*generate_terrain_mesh(SURVEY_TERRAIN_CFG), grid, supersample=3)
    return z, grid


def _perfect_survey_run(tmp: Path, hole_xy=None) -> Path:
    """A drone_lab survey run directory whose map is the terrain ground truth on the survey grid."""
    z, grid = _perfect_survey_map()
    if hole_xy is not None:  # an area the drone did not see
        xs, ys = grid.cell_centers()
        (x0, x1), (y0, y1) = hole_xy
        z[np.ix_((ys > y0) & (ys < y1), (xs > x0) & (xs < x1))] = np.nan
    run = tmp / "survey"
    run.mkdir()
    np.save(run / "elevation_map.npy", np.asarray(z, dtype=np.float32))
    (run / "map_meta.json").write_text(json.dumps({"source": "test", "grid": grid.to_dict()}))
    return run


def test_survey_site_apron_matches_the_terrain_ground_truth():
    """The apron added around a survey map is exactly the simulated terrain's flat border."""
    require("isaaclab")
    require("trimesh")
    from drone_lab.mapping import ground_truth_map
    from drone_lab.teaming.inputs import extend_with_apron, load_elevation, survey_site_bounds
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    terrain, site = survey_site_bounds()
    assert terrain == (-20.0, 20.0, -20.0, 20.0) and site == (-26.0, 26.0, -26.0, 26.0)
    with tempfile.TemporaryDirectory() as tmp:
        z, grid, _ = load_elevation(_perfect_survey_run(Path(tmp)))
    z2, g2, apron = extend_with_apron(z, grid, terrain, site)
    truth, _ = ground_truth_map(*generate_terrain_mesh(SURVEY_TERRAIN_CFG), g2, supersample=3)
    assert apron.sum() == 16928 and np.isfinite(truth[apron]).all()
    assert np.abs(z2[apron] - truth[apron]).max() < 1e-6


def test_rescue_finale_cli_starts_on_the_landing_pad_of_a_survey_map():
    """A drone_lab survey map does not reach the landing pad on the border: the apron is added and the robot starts
    on the pad; --no_apron moves the start onto the map edge (logged); a start with no free cell nearby is reported
    once, not once per person."""
    require("isaaclab")
    require("trimesh")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = _perfect_survey_run(tmp, hole_xy=((8.0, 14.0), (8.0, 14.0)))
        pins = tmp / "pins.json"
        pins.write_text(
            json.dumps(
                {
                    "pins": [
                        {"class": "landing_pad", "x": -23.0, "y": -18.0},
                        {"class": "person", "x": -4.5, "y": -12.5, "pose": "lying"},
                        {"class": "person", "x": -16.0, "y": 5.0, "pose": "standing"},
                    ]
                }
            )
        )
        common = ("--robot", "go2", "--plain_terrain", "--run", str(run), "--pins", str(pins))

        r, plan = _cli(tmp / "pad", *common)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "added the site's flat apron" in r.stdout and plan["map_mode"] == "drone_map"
        assert plan["start_xy"] == plan["start_requested_xy"] == [-23.0, -18.0] and plan["apron_cells"] == 16928
        assert plan["grid"] == {"x_min": -26.125, "y_min": -26.125, "resolution": 0.25, "nx": 209, "ny": 209}
        assert plan["plan"]["success"] and plan["person_xy"] == [-4.5, -12.5]
        assert np.linalg.norm(np.subtract(plan["path_xy"][0], [-23.0, -18.0])) < 0.2

        r, plan = _cli(tmp / "no_apron", *common, "--no_apron")
        assert "WARNING: the start [-23.0, -18.0] is outside the map" in r.stdout and "onto the map edge" in r.stdout
        assert plan["start_xy"] == [-19.625, -18.0] and plan["apron_cells"] == 0 and plan["grid"]["nx"] == 161

        r, plan = _cli(tmp / "blocked", *common, "--start", "11", "11")  # inside the unseen hole
        assert r.returncode == 2 and plan["plan"]["failure"] == "start_blocked"
        assert r.stdout.count("no route from the start") == 1 and "no route to person" not in r.stdout


def test_rescue_finale_cli_plans_on_a_drone_gcs_mission_report():
    """A drone_gcs report (maps/ + detections.json): the robot plans on the drone's map with the drone's pins only
    (a false alarm, a missed crate), starts on the landing pad and is told how far the pin is from the real person."""
    require("isaaclab")
    require("trimesh")
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    z, grid = _perfect_survey_map()
    person = next(o for o in scenario_for(SarSiteCfg(seed=0)).ground_truth()["objects"] if o["name"] == "person_08")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "mission"
        (report / "maps").mkdir(parents=True)
        np.save(report / "maps" / "elevation_mean.npy", np.asarray(z, dtype=np.float32))
        (report / "maps" / "grid.json").write_text(json.dumps({"elevation_grid": grid.to_dict(), "area": [-20, 20]}))
        (report / "detections.json").write_text(
            json.dumps(
                {
                    "frame": "world (local ENU: x east, y north, z up) [m]",
                    "objects": [
                        {"id": 1, "class": "landing_pad", "x": -22.8, "y": -18.1, "confirmed": True},
                        # person_08 of site 0 (lying in the crater), pinned 0.3 m off
                        {"id": 2, "class": "person", "x": person["x"] + 0.3, "y": person["y"], "confirmed": True},
                        {"id": 3, "class": "person", "x": 5.0, "y": 5.0, "confidence": 0.4, "confirmed": False},
                    ],
                }
            )
        )
        r, plan = _cli(Path(tmp) / "out", "--report", str(report))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert plan["map_mode"] == "drone_map" and plan["pins_source"].endswith("detections.json")
        assert [p["id"] for p in plan["pins"]] == ["1", "2"]  # confirmed pins only, no ground truth
        assert plan["apron_cells"] > 0 and plan["start_xy"] == [-23.0, -18.0]  # the site's landing pad
        assert plan["plan"]["success"] and plan["goal_pin"]["id"] == "2"
        check = plan["goal_check"]
        assert (check["true_person"], check["pose"]) == ("person_08", "lying_side")
        assert abs(check["pin_error_m"] - 0.3) < 1e-3
        assert "check: the pin marks person_08" in r.stdout
        # the default robot looks for a stop next to the pin's circle, and none passes in the crater
        assert plan["plan"]["approach"] is None and plan["approach_cfg"]["stand_off_m"] == 1.0
        assert "approach: no stop 1 m or more from the person's footprint" in r.stdout

        # back to the report's landing pad pin, which gets a circle like any goal pin: no person, so no approach
        r, pad = _cli(Path(tmp) / "pad", "--report", str(report), "--goal_pin", "1", "--start", "0", "-22")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert pad["goal_pin"]["class"] == "landing_pad" and pad["plan"]["success"] and pad["plan"]["length_m"] > 20.0
        assert pad["plan"]["approach"] is None and pad["approach_cfg"] is None and "approach:" not in r.stdout


if __name__ == "__main__":
    main_for(globals(), "test_teaming_task")
