"""Spawn the disaster site in Isaac Lab, and the configs of its cameras and lights.

    sar_site = AssetBaseCfg(prim_path="/World/sar", spawn=SarSiteCfg(seed=0))

``pxr`` and ``isaaclab.sim`` are imported inside the functions, so the module can be imported without a simulator.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.utils import configclass

from .asset_cache import asset_cache_dir, localize, prune_cache_copies
from .assets import ASSETS, GROUND_MATERIALS, SEMANTIC_TYPE, SKY_HDRI, asset_root
from .camera import HORIZONTAL_APERTURE, SAR_CAMERA, CameraSpec
from .people import POSES
from .placement import OBJECTS_SUBPATH, SceneObject
from .pose_baking import PoseBaker
from .scenario import Scenario, ScenarioCfg, TerrainSite, generate_scenario

if TYPE_CHECKING:
    from pxr import Usd

    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

logger = logging.getLogger(__name__)

GROUND_TRUTH_CUSTOM_DATA_KEY = "drone_lab:sar_ground_truth"

_SPAWNED: dict[str, Scenario] = {}  # by prim path of the site


@configclass
class SarSiteCfg(SpawnerCfg):
    """Spawns the site. The settings without a comment are explained in :class:`ScenarioCfg`."""

    func: Callable | str = "drone_lab.sar.scene:spawn_sar_site"

    seed: int = 0
    num_people: tuple[int, int] = (6, 10)
    lying_fraction: float = 0.5
    near_block_fraction: float = 0.4
    people_style: str = "natural"
    num_responders: tuple[int, int] = (2, 3)
    num_crates: tuple[int, int] = (7, 10)
    num_barrels: tuple[int, int] = (4, 6)
    num_pallets: tuple[int, int] = (3, 5)
    num_site_cones: tuple[int, int] = (2, 4)
    num_trees: tuple[int, int] = (4, 6)
    trees_inside_area: int = 1
    home_xy: tuple[float, float] | None = None
    survey_clearance: float = 4.0  # has to match commands.survey_target.altitude, or trees reach the flight height
    survey_spacing: float = 4.0

    terrain_generator: object | None = None  # the one of the scene's terrain (None: SURVEY_TERRAIN_CFG)
    terrain_prim_path: str = "/World/ground"
    ground_materials: bool = True  # False keeps the vertex colours of the terrain generator
    label_objects: bool = True  # with the "class" labels instead of those the assets bring along
    asset_cache_dir: str | None = None  # None: see asset_cache.asset_cache_dir

    def scenario_cfg(self) -> ScenarioCfg:
        return ScenarioCfg(
            seed=int(self.seed),
            num_people=tuple(self.num_people),
            lying_fraction=float(self.lying_fraction),
            near_block_fraction=float(self.near_block_fraction),
            people_style=str(self.people_style),
            num_responders=tuple(self.num_responders),
            num_crates=tuple(self.num_crates),
            num_barrels=tuple(self.num_barrels),
            num_pallets=tuple(self.num_pallets),
            num_site_cones=tuple(self.num_site_cones),
            num_trees=tuple(self.num_trees),
            trees_inside_area=int(self.trees_inside_area),
            home_xy=None if self.home_xy is None else tuple(self.home_xy),
            survey_clearance=float(self.survey_clearance),
            survey_spacing=float(self.survey_spacing),
        )


def scenario_for(cfg: SarSiteCfg, site: TerrainSite | None = None) -> Scenario:
    """The scenario that ``cfg`` spawns, without spawning it."""
    site = site if site is not None else TerrainSite(cfg.terrain_generator)
    return generate_scenario(cfg.scenario_cfg(), site=site)


def sar_camera_cfg(
    spec: CameraSpec = SAR_CAMERA,
    data_types: tuple[str, ...] = ("rgb", "distance_to_image_plane", "instance_segmentation"),
) -> CameraCfg:
    """The drone's downward RGB-D camera, with one segmentation id per labelled object."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link/sar_camera",
        update_period=0.0,
        width=spec.width,
        height=spec.height,
        data_types=list(data_types),
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=spec.focal_length,
            horizontal_aperture=HORIZONTAL_APERTURE,
            clipping_range=(spec.clip_near, spec.clip_far),
        ),
        offset=CameraCfg.OffsetCfg(pos=spec.mount_pos, rot=spec.mount_rot_ros, convention="ros"),
        renderer_cfg=_renderer_cfg(),
    )


def fixed_camera_cfg(
    prim_path: str, eye: ArrayLike, target: ArrayLike, width: int, height: int, hfov_deg: float
) -> CameraCfg:
    """A camera that stays at ``eye`` and looks at ``target``."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    focal_px = 0.5 * width / math.tan(math.radians(0.5 * hfov_deg))
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        width=width,
        height=height,
        data_types=["rgb", "instance_segmentation"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_px / width * HORIZONTAL_APERTURE,
            horizontal_aperture=HORIZONTAL_APERTURE,
            clipping_range=(0.1, 1.0e4),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(v) for v in eye), rot=look_at_quat_ros(eye, target), convention="ros"
        ),
        renderer_cfg=_renderer_cfg(),
    )


def _renderer_cfg() -> IsaacRtxRendererCfg:
    """The same for every camera: Isaac Lab refuses cameras with different global settings.

    FXAA, because the default (DLSS) upscales a smaller image, which blurs the ground and smears the landing pad.
    """
    from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

    return IsaacRtxRendererCfg(
        global_settings=IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="FXAA"),
        semantic_filter=f"{SEMANTIC_TYPE}:*",
        colorize_instance_segmentation=False,
        colorize_instance_id_segmentation=False,
        colorize_semantic_segmentation=False,
        enable_scene_partitioning=False,  # the site belongs to no environment, but the camera has to see it
    )


def look_at_quat_ros(eye: ArrayLike, target: ArrayLike) -> tuple[float, float, float, float]:
    """Orientation (x, y, z, w) of a camera at ``eye`` that looks at ``target`` (ROS: x right, y down, z forward)."""
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:  # straight up or down: +Y is up in the image
        right = np.array([1.0 if forward[2] < 0 else -1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return _matrix_to_quat(np.column_stack([right, down, forward]))


def _matrix_to_quat(m: np.ndarray) -> tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) by Shepperd's method, which also works for turns of 180 deg."""
    t = np.trace(m)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w, x, y, z = 0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def sun_light_cfg(intensity: float = 2000.0, elevation_deg: float = 43.0, azimuth_deg: float = 136.0) -> AssetBaseCfg:
    """The sun, with its azimuth counter-clockwise from +X.

    The defaults are where the sun is in the sky texture. Anywhere else, every object casts two shadows.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    # A distant light shines along its own -Z. Tilt it from straight down towards the sun.
    tilt = math.radians(90.0 - elevation_deg)
    azimuth = math.radians(azimuth_deg)
    axis = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
    quat = (*(axis * math.sin(0.5 * tilt)), math.cos(0.5 * tilt))
    return AssetBaseCfg(
        prim_path="/World/sunLight",
        spawn=sim_utils.DistantLightCfg(intensity=intensity, angle=0.53, color=(1.0, 0.96, 0.9)),
        init_state=AssetBaseCfg.InitialStateCfg(rot=tuple(float(v) for v in quat)),
    )


def sky_light_cfg(intensity: float = 1000.0) -> AssetBaseCfg:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=intensity, texture_file=f"{asset_root()}/{SKY_HDRI}"),
    )


def read_camera(cam: Camera, env_index: int = 0, data_types: tuple[str, ...] | None = None) -> dict:
    """One environment's images as numpy arrays, by data type (default: all the camera has).

    Also ``info`` (``idToLabels`` and ``idToSemantics`` of the segmentation), ``pos_w``, ``quat_w_ros`` (x, y, z, w) and
    the intrinsics ``K``.
    """

    def to_numpy(x) -> np.ndarray:
        return getattr(x, "torch", x)[env_index].detach().cpu().numpy()

    data = cam.data
    out = {}
    for name in data_types or cam.cfg.data_types:
        if name in data.output:
            image = to_numpy(data.output[name])
            out[name] = image[..., 0] if image.shape[-1] == 1 else image
    if "rgb" in out:
        out["rgb"] = out["rgb"][..., :3].astype(np.uint8)
    out["info"] = (data.info or {}).get("instance_segmentation") or {}
    out["pos_w"] = to_numpy(data.pos_w).astype(float)
    out["quat_w_ros"] = to_numpy(data.quat_w_ros).astype(float)
    out["K"] = to_numpy(data.intrinsic_matrices).astype(float)
    return out


def get_spawned_scenario(prim_path: str = "/World/sar") -> Scenario | None:
    """The scenario this process has spawned at ``prim_path``."""
    return _SPAWNED.get(prim_path)


def spawn_sar_site(
    prim_path: str,
    cfg: SarSiteCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Usd.Prim:
    """Spawn the site and return its root prim. Isaac Lab passes the other arguments to every spawner, unused here."""
    import isaaclab.sim as sim_utils

    t0 = time.time()
    stage = sim_utils.get_current_stage()
    site = TerrainSite(cfg.terrain_generator)
    scenario = scenario_for(cfg, site)
    _check_stage_terrain(site, cfg.terrain_prim_path)

    root = stage.DefinePrim(prim_path, "Xform")
    stage.DefinePrim(f"{prim_path}/{OBJECTS_SUBPATH}", "Xform")
    cache_dir = asset_cache_dir(cfg.asset_cache_dir)
    prune_cache_copies(cache_dir)

    if cfg.ground_materials:
        try:
            _apply_ground_materials(site, cfg.terrain_prim_path, f"{prim_path}/Looks")
            _spawn_apron(f"{prim_path}/apron", scenario.home, scenario.cfg.apron_half)
        except Exception as exc:  # only looks: a mission can go on without them
            logger.warning("Ground materials failed (%s); keeping the vertex colours.", exc)
    for obj in scenario.objects:
        _spawn_object(obj, obj.prim_path(prim_path), cache_dir, cfg.label_objects)

    root.SetCustomDataByKey(GROUND_TRUTH_CUSTOM_DATA_KEY, json.dumps(scenario.ground_truth(prim_path)))
    _SPAWNED[prim_path] = scenario
    counts = {category: n for category, n in scenario.counts().items() if n}
    print(
        f"[drone_lab.sar] site seed {scenario.cfg.seed} ({scenario.cfg.people_style} people): {counts} spawned in "
        f"{time.time() - t0:.1f} s (asset cache: {cache_dir or 'Isaac Lab default (/tmp)'})",
        flush=True,
    )
    return root


def _check_stage_terrain(site: TerrainSite, terrain_prim_path: str) -> None:
    """Warn if the terrain on the stage is not the one the objects were placed on."""
    from drone_lab.tasks.survey.mdp.terrain_utils import terrain_mesh_from_stage

    mesh = terrain_mesh_from_stage(terrain_prim_path)
    if mesh is None:
        logger.warning("No terrain mesh under %s: cannot check the ground of the site.", terrain_prim_path)
        return
    vertices, _ = mesh
    if vertices.shape != site.vertices.shape or np.abs(vertices - site.vertices).max() > 1e-3:
        logger.warning("The terrain on the stage is not the one of the site: objects may float or sink.")


def _spawn_object(obj: SceneObject, path: str, cache_dir: str | None, label: bool) -> None:
    from pxr import UsdGeom

    import isaaclab.sim as sim_utils

    if obj.category == "landing_pad":
        prim = _spawn_landing_pad(path, obj.position, radius=obj.half_extents[0])
    else:
        spec = ASSETS[obj.asset]
        if obj.pose in POSES:
            usd_path = _pose_baker(cache_dir).usd(spec.key, spec.path, obj.pose)
        else:
            usd_path = localize(spec.url, cache_dir)
        prim = sim_utils.get_current_stage().DefinePrim(path, "Xform")
        if not prim.GetReferences().AddReference(usd_path):
            raise RuntimeError(f"could not reference {usd_path} at {path}")
        scale = obj.scale * obj.unit_scale
        sim_utils.standardize_xform_ops(prim, translation=obj.position, orientation=obj.quat_xyzw, scale=(scale,) * 3)
    if label:
        _clear_semantics(prim)
        if obj.labeled:
            sim_utils.add_labels(prim, labels=[obj.category], instance_name=SEMANTIC_TYPE)
    UsdGeom.Imageable(prim).MakeVisible()


@cache
def _pose_baker(cache_dir: str | None) -> PoseBaker:
    """One per process, because it keeps the characters in memory."""
    out_dir = os.path.join(cache_dir, "posed_people") if cache_dir else None
    return PoseBaker(lambda url: localize(url, cache_dir), asset_root(), out_dir)


def _clear_semantics(prim: Usd.Prim) -> None:
    """Remove the labels an asset brought along, in the new and in the old format."""
    from pxr import Usd

    for p in Usd.PrimRange(prim):
        for schema in list(p.GetAppliedSchemas()):
            if schema.startswith(("SemanticsLabelsAPI:", "SemanticsAPI:")):
                p.RemoveAppliedSchema(schema)
        for attr in p.GetAttributes():
            name = attr.GetName()
            if name.startswith("semantics:labels:") or (name.startswith("semantic:") and ":params:" in name):
                attr.Block()


def _spawn_landing_pad(path: str, position: Sequence[float], radius: float) -> Usd.Prim:
    """A dark disk with a yellow ring and a white H. Only the disk has a collider."""
    import isaaclab.sim as sim_utils

    root = sim_utils.get_current_stage().DefinePrim(path, "Xform")
    sim_utils.standardize_xform_ops(root, translation=tuple(position), orientation=(0.0, 0.0, 0.0, 1.0))

    def paint(*rgb: float):
        return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.7, metallic=0.0)

    dark, yellow, white = paint(0.06, 0.07, 0.08), paint(0.95, 0.72, 0.05), paint(0.95, 0.95, 0.95)
    collider = sim_utils.UsdPhysicsCollisionCfg()
    disk, box = sim_utils.CylinderCfg, sim_utils.CuboidCfg
    h = 0.04
    parts = {  # shape, x, z
        "base": (disk(radius=radius, height=h, visual_material=dark, collision_props=collider), 0.0, 0.5 * h),
        "ring": (disk(radius=0.9 * radius, height=0.004, visual_material=yellow), 0.0, h + 0.002),
        "inner": (disk(radius=0.8 * radius, height=0.004, visual_material=dark), 0.0, h + 0.004),
        "h_left": (box(size=(0.16, 0.9, 0.004), visual_material=white), -0.3, h + 0.007),
        "h_right": (box(size=(0.16, 0.9, 0.004), visual_material=white), 0.3, h + 0.007),
        "h_bar": (box(size=(0.6, 0.16, 0.004), visual_material=white), 0.0, h + 0.007),
    }
    for name, (shape, x, z) in parts.items():
        shape.func(f"{path}/{name}", shape, translation=(x, 0.0, z))
    return root


def _spawn_apron(path: str, home: Sequence[float], half: float) -> None:
    """The asphalt square around the landing pad. The terrain there is only a few big triangles, too coarse to paint."""
    import isaaclab.sim as sim_utils

    thickness = 0.004
    cfg = sim_utils.CuboidCfg(size=(2.0 * half, 2.0 * half, thickness), visual_material=_ground_mdl_cfg("asphalt"))
    cfg.func(path, cfg, translation=(float(home[0]), float(home[1]), float(home[2]) + 0.5 * thickness))


def _ground_mdl_cfg(material: str):
    """Spawner config of a ground material. The texture is projected in world space, so neighbouring faces match."""
    from isaaclab.sim.spawners.materials import MdlFileCfg

    @configclass
    class GroundMdlCfg(MdlFileCfg):
        world_or_object: bool | None = True  # an input of OmniPBR that MdlFileCfg does not have

    mat = GROUND_MATERIALS[material]
    return GroundMdlCfg(
        mdl_path=mat.url,
        project_uvw=True,
        texture_scale=(mat.texture_scale, mat.texture_scale),
        albedo_brightness=mat.albedo_brightness,
    )


def _apply_ground_materials(site: TerrainSite, terrain_prim_path: str, looks_path: str) -> None:
    """Bind the ground materials to the faces of the terrain mesh."""
    from pxr import UsdGeom, UsdShade

    import isaaclab.sim as sim_utils

    from drone_lab.tasks.survey.mdp.terrain_utils import terrain_mesh_from_stage

    stage = sim_utils.get_current_stage()
    mesh_prim = sim_utils.get_first_matching_child_prim(terrain_prim_path, lambda p: p.GetTypeName() == "Mesh")
    if mesh_prim is None:
        raise RuntimeError(f"no terrain mesh under {terrain_prim_path}")
    materials = terrain_face_materials(site, *terrain_mesh_from_stage(terrain_prim_path))
    stage.DefinePrim(looks_path, "Scope")
    binding = UsdShade.MaterialBindingAPI.Apply(mesh_prim)
    for name in sorted(set(materials.tolist())):
        path = f"{looks_path}/ground_{name}"
        cfg = _ground_mdl_cfg(name)
        cfg.func(path, cfg)
        faces = np.nonzero(materials == name)[0].astype(np.int32).tolist()
        subset = binding.CreateMaterialBindSubset(f"ground_{name}", faces, UsdGeom.Tokens.face)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(
            UsdShade.Material(stage.GetPrimAtPath(path)), UsdShade.Tokens.strongerThanDescendants
        )
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)


def terrain_face_materials(site: TerrainSite, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The key in ``GROUND_MATERIALS`` for every terrain face, by the kind of tile it is on."""
    corners = vertices[faces]
    x, y, z = corners.mean(axis=1).T
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    upright = np.abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    a = site.area
    inside = (x >= a.x_min) & (x < a.x_max) & (y >= a.y_min) & (y < a.y_max)
    row = (x - a.x_min) // site.tile_size[0]
    col = (y - a.y_min) // site.tile_size[1]
    by_tile = {
        "hills": "grass",
        "waves": "grass",
        "pyramid": "soil",
        "pit": "soil",
        "rough": "gravel",
        "stairs": "concrete",
        "blocks": "gravel",
    }
    materials = np.full(len(faces), "grass", dtype=object)
    for (r, c), tile in site.tiles.items():
        on_tile = inside & (row == r) & (col == c)
        materials[on_tile] = by_tile.get(tile, "soil")
        if tile == "blocks":  # the tops and walls of the blocks, with rubble between them
            materials[on_tile & ((z > 0.05) | (upright < 0.9))] = "concrete"
    return materials
