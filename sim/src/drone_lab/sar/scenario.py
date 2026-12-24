"""Generate the disaster site for a seed: which object stands where on the survey terrain.

Runs on the CPU, on the same terrain mesh the simulator imports. The same seed always gives the same site.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from drone_lab.mapping import MeshHeightQuery

from .assets import ASSETS, CLASS_IDS, CLASSES, SEMANTIC_TYPE, UNLABELED, AssetSpec, asset_root, assets_of
from .camera import SAR_CAMERA
from .natural_people import RESPONDER_GROUP, pose_people  # noqa: F401 (other modules import the group from here)
from .people import PEOPLE_STYLES
from .placement import Candidate, Placer, SceneObject, pose_family, pose_quaternion  # noqa: F401 (the last two as well)

if TYPE_CHECKING:
    from isaaclab.terrains import TerrainGeneratorCfg

GROUND_TRUTH_FORMAT = "drone_lab.sar.ground_truth/v1"


@dataclass(frozen=True)
class ScenarioCfg:
    """What to put on the site. Ranges are inclusive and drawn per seed."""

    seed: int = 0
    num_people: tuple[int, int] = (6, 10)
    lying_fraction: float = 0.5
    near_block_fraction: float = 0.4  # people right next to a step of at least 0.6 m, mostly a collapsed building
    people_style: str = "natural"  # or "tpose": the characters as shipped, without responders
    num_responders: tuple[int, int] = (2, 3)  # natural style only
    num_vehicles: int = 1
    num_crates: tuple[int, int] = (7, 10)
    num_barrels: tuple[int, int] = (4, 6)
    num_pallets: tuple[int, int] = (3, 5)
    num_site_cones: tuple[int, int] = (2, 4)
    pad_cones: bool = True  # a traffic cone at each corner of the apron
    num_trees: tuple[int, int] = (4, 6)
    trees_inside_area: int = 1  # the other trees stand on the border
    area_margin: float = 0.75  # distance of labelled objects from the edge of the survey area [m]
    gap: float = 0.6  # free distance between two objects [m]
    cluster_gap: float = 0.12  # the same within a pile of crates or barrels [m]
    home_xy: tuple[float, float] | None = None  # landing pad; None: next to the start of the survey path
    pad_radius: float = 1.25
    apron_half: float = 3.0  # half size of the asphalt square around the pad [m]
    survey_clearance: float = 4.0  # flight height above the highest terrain [m]
    survey_spacing: float = 4.0  # distance between the lines of the survey path [m]
    tree_top_margin: float = 2.0  # trees end this far below the flight height [m]
    max_tries: int = 3000  # random places to try per object


class TerrainSite:
    """The survey terrain on the CPU: its mesh, its heights and what each tile is."""

    def __init__(self, terrain_cfg: TerrainGeneratorCfg | None = None):
        from drone_lab.terrain import SURVEY_TERRAIN_CFG, terrain_area

        self.cfg = terrain_cfg if terrain_cfg is not None else SURVEY_TERRAIN_CFG
        self.vertices, self.faces, self.tiles = _generate_terrain(self.cfg)
        self._query = MeshHeightQuery(self.vertices, self.faces)
        self.area = terrain_area(self.cfg)
        b = float(self.cfg.border_width)
        self.bounds = (self.area.x_min - b, self.area.x_max + b, self.area.y_min - b, self.area.y_max + b)
        self.tile_size = (float(self.cfg.size[0]), float(self.cfg.size[1]))

    def heights(self, xy: np.ndarray) -> np.ndarray:
        """Terrain height at world points (N, 2) [m], NaN outside the terrain."""
        return self._query(np.asarray(xy, dtype=np.float64).reshape(-1, 2))

    def height(self, x: float, y: float) -> float:
        return float(self.heights(np.array([[x, y]]))[0])

    def tile_of(self, x: float, y: float) -> str:
        """Name of the sub-terrain at (x, y), or "border"."""
        a = self.area
        if not (a.x_min <= x < a.x_max and a.y_min <= y < a.y_max):
            return "border"
        return self.tiles[int((x - a.x_min) // self.tile_size[0]), int((y - a.y_min) // self.tile_size[1])]

    def terrain_z_range(self, inset: float = 0.0) -> tuple[float, float]:
        """Lowest and highest terrain inside the survey area shrunk by ``inset`` (negative: grown) [m]."""
        z = self.vertices[self.area.inset(inset).contains(self.vertices[:, :2]), 2]
        return float(z.min()), float(z.max())

    def flight_z(self, clearance: float = 4.0, spacing: float = 4.0) -> float:
        """Height of the survey flight, as in ``SurveyCarrotCommand``: above the area and the band for the U-turns."""
        return self.terrain_z_range(inset=-0.5 * spacing - 0.5)[1] + float(clearance)

    def in_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Is (x, y) on the terrain (with its border), at least ``margin`` from the edge?"""
        x0, x1, y0, y1 = self.bounds
        return x0 + margin <= x <= x1 - margin and y0 + margin <= y <= y1 - margin


def _generate_terrain(cfg: TerrainGeneratorCfg) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], str]]:
    """Vertices, faces and the sub-terrain name of every tile (row along x, column along y)."""
    from isaaclab.terrains import TerrainGenerator
    from isaaclab.utils import clone

    tiles = {}

    class RecordingGenerator(TerrainGenerator):  # Isaac Lab does not keep which sub-terrain it drew for a tile
        def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
            tiles[int(row), int(col)] = next(k for k, v in self.cfg.sub_terrains.items() if v is sub_terrain_cfg)
            super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)

    mesh = RecordingGenerator(clone(cfg), device="cpu").terrain_mesh
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64), tiles


@dataclass
class Scenario:
    """A generated site."""

    cfg: ScenarioCfg
    objects: list[SceneObject]
    home: tuple[float, float, float]  # centre of the landing pad, on the ground
    area: tuple[float, float, float, float]  # x_min, x_max, y_min, y_max
    bounds: tuple[float, float, float, float]  # the same with the border
    flight_z: float
    terrain_z: tuple[float, float]  # lowest and highest terrain in the area
    tiles: dict[tuple[int, int], str]
    terrain_seed: int | None

    def by_category(self, category: str) -> list[SceneObject]:
        return [o for o in self.objects if o.category == category]

    def labeled(self) -> list[SceneObject]:
        """Everything but the trees."""
        return [o for o in self.objects if o.labeled]

    def counts(self) -> dict[str, int]:
        return {category: len(self.by_category(category)) for category in (*CLASSES, UNLABELED)}

    def ground_truth(self, site_prim_path: str = "/World/sar") -> dict:
        """The site as a dictionary for JSON."""
        area_keys = ("x_min", "x_max", "y_min", "y_max")
        cfg = asdict(self.cfg)
        if self.cfg.people_style == "tpose":  # these files stay as they were before there were natural people
            del cfg["people_style"], cfg["num_responders"]
        return {
            "format": GROUND_TRUTH_FORMAT,
            "seed": self.cfg.seed,
            "frame": "world: x/y horizontal, z up, metres; the survey env origin is the world origin",
            "asset_root": asset_root(),
            "semantic_type": SEMANTIC_TYPE,
            "classes": list(CLASSES),
            "class_ids": dict(CLASS_IDS),
            "unlabeled_category": UNLABELED,
            "site_prim_path": site_prim_path,
            "area": dict(zip(area_keys, self.area, strict=True)),
            "site_bounds": dict(zip(area_keys, self.bounds, strict=True)),
            "terrain": {
                "generator_seed": self.terrain_seed,
                "z_min": round(self.terrain_z[0], 3),
                "z_max": round(self.terrain_z[1], 3),
                "tiles": {f"{row},{col}": name for (row, col), name in sorted(self.tiles.items())},
            },
            "home": {
                "x": round(self.home[0], 3),
                "y": round(self.home[1], 3),
                "z": round(self.home[2], 3),
                "landing_pad": self.by_category("landing_pad")[0].name,
            },
            "survey": {
                "flight_z": round(self.flight_z, 3),
                "clearance": self.cfg.survey_clearance,
                "spacing": self.cfg.survey_spacing,
            },
            "camera": SAR_CAMERA.to_dict(),
            "counts": self.counts(),
            "counts_in_area": {c: sum(o.in_area for o in self.by_category(c)) for c in CLASSES},
            "scenario_cfg": cfg,
            "objects": [_object_record(i, o, site_prim_path) for i, o in enumerate(self.objects)],
        }

    def save_ground_truth(self, path: str | Path, site_prim_path: str = "/World/sar") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.ground_truth(site_prim_path), indent=1))
        return path


def _object_record(index: int, o: SceneObject, site_prim_path: str) -> dict:
    x, y, z = _rounded(o.center)
    return {
        "id": index,
        "name": o.name,
        "class": o.category if o.labeled else None,
        "class_id": CLASS_IDS[o.category] if o.labeled else None,
        "category": o.category,
        "labeled": o.labeled,
        "asset": o.asset,
        "url": ASSETS[o.asset].url if o.asset in ASSETS else None,  # the landing pad has no file
        "prim_path": o.prim_path(site_prim_path),
        "x": x,  # the centre of the box: the origin of a lying person is at the feet
        "y": y,
        "z": z,
        "pose": o.pose,
        "position": _rounded(o.position),
        "center": [x, y, z],
        "yaw_deg": round(math.degrees(o.yaw), 2),
        "quat_xyzw": _rounded(o.quat_xyzw, 6),
        "scale": round(o.scale, 4),
        "unit_scale": o.unit_scale,
        "size": _rounded([2 * h for h in o.half_extents]),
        "aabb_min": _rounded(o.aabb_min),
        "aabb_max": _rounded(o.aabb_max),
        "footprint_xy": [_rounded(p) for p in o.footprint_xy],
        "ground_z": round(o.ground_z, 3),
        "in_area": o.in_area,
        "near_block": o.near_block,
        "near_step": o.near_step,
        "group": o.group,
    }


def _rounded(values, digits: int = 3) -> list[float]:
    return [round(float(v), digits) for v in values]


def generate_scenario(cfg: ScenarioCfg | None = None, site: TerrainSite | None = None, **overrides: Any) -> Scenario:
    """Generate the site for ``cfg``, with single settings replaced by ``overrides`` (``seed=3``).

    Building the terrain takes about a second, so pass ``site`` to use it again.
    """
    cfg = replace(cfg or ScenarioCfg(), **overrides)
    if cfg.people_style not in PEOPLE_STYLES:
        raise ValueError(f"people_style must be one of {PEOPLE_STYLES}, not {cfg.people_style!r}")
    site = site if site is not None else TerrainSite()
    placer = Placer(site, cfg, np.random.default_rng([int(cfg.seed), 0x5A12]))

    # Every seed depends on this order: each step draws from the same random stream.
    home = _place_landing_pad(placer)
    for _ in range(cfg.num_vehicles):
        placer.place_random(assets_of("vehicle"))
    _place_people(placer)
    _place_clusters(placer, "crate", cfg.num_crates, sizes=(1, 2, 3, 4))
    _place_clusters(placer, "barrel", cfg.num_barrels, sizes=(1, 2, 3))
    for _ in range(_draw_count(placer, cfg.num_pallets)):
        placer.place_random(assets_of("pallet"))
    for _ in range(_draw_count(placer, cfg.num_site_cones)):
        placer.place_random(assets_of("cone"))
    for i in range(_draw_count(placer, cfg.num_trees)):
        placer.place_random(assets_of(UNLABELED), region="area" if i < cfg.trees_inside_area else "border", gap=0.3)
    if cfg.people_style == "natural":
        pose_people(placer)

    return Scenario(
        cfg=cfg,
        objects=placer.objects,
        home=home,
        area=site.area.as_tuple(),
        bounds=site.bounds,
        flight_z=placer.flight_z,
        terrain_z=site.terrain_z_range(),
        tiles=dict(site.tiles),
        terrain_seed=site.cfg.seed,
    )


def _draw_count(placer: Placer, bounds: tuple[int, int]) -> int:
    return int(placer.rng.integers(int(bounds[0]), int(bounds[1]) + 1))


def _default_home(site: TerrainSite, cfg: ScenarioCfg) -> tuple[float, float]:
    """3 m outside the survey area, level with the first line of the survey path."""
    if cfg.home_xy is not None:
        return float(cfg.home_xy[0]), float(cfg.home_xy[1])
    a = site.area
    n_lines = max(1, math.ceil((a.y_max - a.y_min) / cfg.survey_spacing - 1e-9))
    return a.x_min - 3.0, a.y_min + 0.5 * (a.y_max - a.y_min) / n_lines


def _place_landing_pad(placer: Placer) -> tuple[float, float, float]:
    """The pad, its cones and an apron that stays free of everything else. Returns the pad's centre on the ground."""
    cfg = placer.cfg
    x, y = _default_home(placer.site, cfg)
    r = cfg.pad_radius
    spec = AssetSpec("landing_pad", "landing_pad", "", (-r, -r, 0.0), (r, r, 0.049))  # built by the spawner, no file
    pad = placer.try_place(Candidate(spec, "upright", 0.0, 1.0, x, y), region="any")
    if pad is None:
        raise RuntimeError(f"landing pad does not fit at {x, y}: the ground there is not flat")
    home = (pad.center[0], pad.center[1], pad.ground_z)
    if cfg.pad_cones:
        cone = ASSETS["traffic_cone"]
        d = cfg.apron_half - 0.8
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            yaw = float(placer.rng.uniform(-math.pi, math.pi))
            corner = Candidate(cone, "upright", yaw, cone.scale_range[0], home[0] + sx * d, home[1] + sy * d)
            placer.try_place(corner, region="any", group="pad_cones", gap=0.0)
    placer.keepout.append((home[0], home[1], cfg.apron_half * 1.2))
    return home


def _place_people(placer: Placer) -> None:
    """People in a T-pose, standing or lying flat. The first ones go next to a step, as long as there is room."""
    cfg, rng = placer.cfg, placer.rng
    characters = assets_of("person")
    order = rng.permutation(len(characters))
    n_people = _draw_count(placer, cfg.num_people)
    n_near = int(round(cfg.near_block_fraction * n_people))
    for i in range(n_people):
        lying = rng.uniform() < cfg.lying_fraction
        lying_pose = "lying_face_up" if rng.uniform() < 0.6 else "lying_face_down"  # drawn for everybody
        pose = lying_pose if lying else "standing"
        character = [characters[int(order[i % len(order)])]]
        placed = placer.place_random(character, pose=pose, require_near_step=i < n_near)
        if placed is None and i < n_near:
            placer.place_random(character, pose=pose)


def _place_clusters(placer: Placer, category: str, count: tuple[int, int], sizes: tuple[int, ...]) -> None:
    """Piles of crates or barrels."""
    specs = assets_of(category)
    total = _draw_count(placer, count)
    placed = pile = 0
    while placed < total and pile < 4 * total:
        pile += 1
        size = int(min(total - placed, placer.rng.choice(sizes)))
        first = placer.place_random(specs, group=f"{category}_pile_{pile:02d}")
        if first is None:
            break
        placed += 1
        for _ in range(size - 1):
            near = (first.center[0], first.center[1], 1.6)
            if placer.place_random(specs, group=first.group, near=near, tries=300) is not None:
                placed += 1
