"""Turns an Isaac Lab velocity task for a legged robot into the rescue task.

Robot, actions and policy inputs stay as they were trained, so a checkpoint of the velocity task walks the route
unchanged. Its velocity command now comes from a path follower, the terrain is the one the drone mapped, and resets are
not random.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns
from isaaclab.sim.spawners.materials import MdlFileCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, NUCLEUS_ASSET_ROOT_DIR

from drone_lab.sar.scene import sky_light_cfg, sun_light_cfg
from drone_lab.tasks.rescue import mdp as rescue_mdp
from drone_lab.tasks.rescue.site import RescueSiteCfg
from drone_lab.terrain import SURVEY_TERRAIN_CFG

if TYPE_CHECKING:
    from isaaclab.terrains import TerrainGeneratorCfg
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

COMMAND_NAME = "base_velocity"  # the name in the velocity task, by which the policy input reads it
SITE_PRIM_PATH = "/World/sar"
MAPPING_SENSOR = "mapping_scanner"  # scene name of the robot's own range sensor
PERSON_USD = f"{ISAAC_NUCLEUS_DIR}/People/Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd"

# For a walk without a planned route [m]: from the landing pad on the flat border to a gap between collapsed buildings.
DEFAULT_START_XY = (-23.0, -18.0)
DEFAULT_GOAL_XY = (-4.5, -12.5)


@configclass
class WorldProjectedMdlCfg(MdlFileCfg):
    """A ground material whose texture runs on from one terrain face to the next."""

    world_or_object: bool | None = True


def person_asset_cfg(xy: tuple[float, float], z: float = 0.0, *, lying: bool = False, yaw: float = 0.0) -> AssetBaseCfg:
    """A person without collisions on ground of height ``z``, standing at ``xy`` or lying centred on it."""
    roll, pos = 0.0, (xy[0], xy[1], z)
    if lying:
        # The asset stands facing -y, with its origin between the feet: 0.9 m from the middle of the body, and half
        # the depth of the body (0.19 m) above the ground once it lies.
        roll = -math.pi / 2
        pos = (xy[0] + 0.9 * math.sin(yaw), xy[1] - 0.9 * math.cos(yaw), z + 0.19)
    sr, cr = math.sin(roll / 2), math.cos(roll / 2)
    sy, cy = math.sin(yaw / 2), math.cos(yaw / 2)
    return AssetBaseCfg(
        prim_path="/World/Person",
        spawn=sim_utils.UsdFileCfg(
            usd_path=PERSON_USD, collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=(sr * cy, sr * sy, cr * sy, cr * cy)),  # x, y, z, w
    )


def add_sar_site(cfg: LocomotionVelocityRoughEnvCfg, seed: int = 0) -> None:
    """Put the drone mission's site ``seed`` on the terrain: people, objects, ground materials and lights."""
    terrain = cfg.scene.terrain
    terrain.visual_material = None  # the site brings one per tile
    site = RescueSiteCfg(
        seed=int(seed), terrain_generator=terrain.terrain_generator, terrain_prim_path=terrain.prim_path
    )
    cfg.scene.sar_site = AssetBaseCfg(prim_path=SITE_PRIM_PATH, spawn=site)
    cfg.scene.sky_light = sky_light_cfg(intensity=800.0)
    cfg.scene.sun_light = sun_light_cfg(intensity=2000.0, elevation_deg=43.0, azimuth_deg=136.0)
    cfg.scene.person = None


def use_plain_terrain(cfg: LocomotionVelocityRoughEnvCfg, person: AssetBaseCfg | None = None) -> None:
    """Bare rocky soil instead of a site, with at most one ``person``."""
    for name in ("sar_site", "sun_light"):
        if hasattr(cfg.scene, name):
            setattr(cfg.scene, name, None)
    cfg.scene.terrain.visual_material = WorldProjectedMdlCfg(
        mdl_path=f"{NUCLEUS_ASSET_ROOT_DIR}/NVIDIA/Materials/Base/Natural/Soil_Rocky.mdl",
        project_uvw=True,
        texture_scale=(0.25, 0.25),
    )
    cfg.scene.person = person


def add_mapping_sensor(cfg: LocomotionVelocityRoughEnvCfg, objects: Iterable[Mapping] = ()) -> None:
    """Give the robot a range sensor on its trunk that sees the terrain and the ``objects`` of the site.

    ``objects`` are the site's ground-truth records. The policy keeps its own height scanner, which sees the terrain
    only.
    """
    targets: list = [cfg.scene.terrain.prim_path]
    for o in objects:
        path = str(o["prim_path"])
        if o.get("category") == "tree":
            # Only the trunk: the ray caster would put the one branch that all branches are copied from at the tree's
            # foot.
            path = f"{path}/[^/]*_trunk"
        targets.append(MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr=path, track_mesh_transforms=False))
    sensor = MultiMeshRayCasterCfg(
        prim_path=cfg.scene.height_scanner.prim_path,
        mesh_prim_paths=targets,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.15)),
        ray_alignment="yaw",  # stays level when the trunk tilts
        pattern_cfg=patterns.LidarPatternCfg(
            channels=24,
            vertical_fov_range=(-40.0, 10.0),  # from the ground less than a metre away to above the robot
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=1.5,
        ),
        max_distance=8.0,
        update_period=0.0,
        debug_vis=False,
    )
    setattr(cfg.scene, MAPPING_SENSOR, sensor)


def apply_rescue_task(
    cfg: LocomotionVelocityRoughEnvCfg,
    *,
    terrain_generator: TerrainGeneratorCfg = SURVEY_TERRAIN_CFG,
    num_envs: int = 1,
    episode_length_s: float = 300.0,
    person: AssetBaseCfg | None = None,
    site_seed: int | None = None,
) -> LocomotionVelocityRoughEnvCfg:
    """Change the config of a velocity task in place and return it.

    With ``site_seed`` the terrain gets that disaster site, else it stays bare with ``person`` on it.
    """
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = episode_length_s

    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    terrain.terrain_generator = replace(terrain_generator, curriculum=False)
    terrain.use_terrain_origins = False
    terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None
    if site_seed is not None:
        add_sar_site(cfg, site_seed)
    else:
        use_plain_terrain(cfg, person)

    velocity = cfg.commands.base_velocity
    cfg.commands.base_velocity = rescue_mdp.PathFollowCommandCfg(
        asset_name=velocity.asset_name,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=tuple(velocity.ranges.lin_vel_x),
            lin_vel_y=tuple(velocity.ranges.lin_vel_y),
            ang_vel_z=tuple(velocity.ranges.ang_vel_z),
        ),
        start_xy=DEFAULT_START_XY,
        goal_xy=DEFAULT_GOAL_XY,
        debug_vis=True,
    )
    cfg.observations.policy.enable_corruption = False

    events = cfg.events
    for name in ("add_base_mass", "base_com", "base_external_force_torque", "push_robot"):
        setattr(events, name, None)
    events.reset_base = EventTerm(
        func=rescue_mdp.reset_root_on_route, mode="reset", params={"command_name": COMMAND_NAME}
    )
    events.reset_robot_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))

    cfg.terminations.flipped = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": 1.2})
    cfg.terminations.goal_reached = DoneTerm(
        func=rescue_mdp.route_complete, params={"command_name": COMMAND_NAME, "hold_s": 3.0}, time_out=True
    )
    return cfg
