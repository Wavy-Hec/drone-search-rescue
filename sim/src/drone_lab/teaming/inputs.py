"""What the planner works on: elevation maps of a drone run or of the simulated terrain, pins, and obstacle cells.

An elevation map is a ``(ny, nx)`` array of heights [m] with its ``GridSpec``. Row 0 is the south edge, NaN means
unknown.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from drone_lab.mapping import GridSpec

from .traversability import Footprint

if TYPE_CHECKING:
    from isaaclab.terrains import TerrainGeneratorCfg

# Radius of an object's own extent per class [m]; the planner adds the robot's radius.
DEFAULT_FOOTPRINT_RADII: dict[str, float] = {
    "person": 0.6,  # a person lying down is about 1.8 m long
    "vehicle": 2.2,
    "car": 2.2,
    "truck": 3.0,
    "forklift": 1.8,
    "crate": 0.8,
    "box": 0.6,
    "barrel": 0.45,
    "pallet": 0.8,
    "cone": 0.25,
    "traffic_cone": 0.25,
    "tree": 0.8,
    "tent": 1.6,
    "tarp": 1.2,
    "rubble": 0.8,
    "landing_pad": 0.0,  # flat, the robot walks on it
}
DEFAULT_FOOTPRINT_RADIUS = 0.5  # of any other class [m]

# Least horizontal part of a unit face vector for a face that looks along the ground. In people_poses.json lying on the
# back gives 0.39-0.65 and every other pose 0.98-1.0.
FACE_MIN_HORIZONTAL = 0.7


@dataclass(frozen=True)
class Pin:
    """An object on the map, pinned by the drone or taken from the ground truth."""

    id: str
    label: str
    x: float
    y: float
    z: float = math.nan
    confidence: float = math.nan
    confirmed: bool = True
    radius: float | None = None  # footprint radius instead of the class's [m]
    polygon: tuple[tuple[float, float], ...] | None = None  # exact footprint outline [m, world]
    pose: str = ""  # of a person when known, e.g. "lying_face_up"
    # Unit vector the face of a ground-truth person looks along the ground; None when unknown or looking up or down.
    face_xy: tuple[float, float] | None = None

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def to_dict(self) -> dict:
        """JSON record that :func:`pins_from_data` reads back; unknown fields are left out."""
        d = {"id": self.id, "class": self.label, "x": round(self.x, 3), "y": round(self.y, 3)}
        if math.isfinite(self.z):
            d["z"] = round(self.z, 3)
        if math.isfinite(self.confidence):
            d["confidence"] = round(self.confidence, 4)
        d["confirmed"] = bool(self.confirmed)
        if self.radius is not None:
            d["radius"] = self.radius
        if self.pose:
            d["pose"] = self.pose
        if self.polygon is not None:
            d["footprint_xy"] = [[round(float(a), 3), round(float(b), 3)] for a, b in self.polygon]
        if self.face_xy is not None:
            d["face_xy"] = [round(float(v), 4) for v in self.face_xy]
        return d


def load_pins(path: str | Path, *, confirmed_only: bool = True) -> list[Pin]:
    """Pins from a JSON file, see :func:`pins_from_data`."""
    data = json.loads(Path(path).expanduser().read_text())
    return pins_from_data(data, confirmed_only=confirmed_only, source=str(path))


def pins_from_data(data: dict | list, *, confirmed_only: bool = True, source: str = "data") -> list[Pin]:
    """Pins from a list of records or a dict that holds one: the ground station's ``detections.json``, the objects of
    a site's ground truth, or a hand-written ``{"pins": [{"class": "person", "x": 1.0, "y": 2.0}]}``.

    Records without a class or a position are skipped. ``source`` names the data in error messages.
    """
    items = data
    if isinstance(data, dict):
        lists = (data.get(key) for key in ("objects", "pins", "detections", "finds", "items"))
        items = next((v for v in lists if isinstance(v, list)), None)
        if items is None:
            raise ValueError(f"{source}: no list of pins found (expected 'objects', 'pins' or 'detections')")
    if not isinstance(items, list):
        raise ValueError(f"{source}: pins must be a list")
    pins = [_pin_from_record(d, i) for i, d in enumerate(items) if isinstance(d, dict)]
    return [p for p in pins if p is not None and (p.confirmed or not confirmed_only)]


def _first(record: dict, *keys: str):
    """The first of the record's ``keys`` that has a value, else None."""
    return next((record[k] for k in keys if record.get(k) is not None), None)


def _pin_from_record(d: dict, index: int) -> Pin | None:
    # A ground-truth record has its class in "category" (a tree's "class" is null) and a unique "name" (person_03).
    label = _first(d, "class", "label", "cls", "category", "name")
    # The centre of the object comes first: the origin of a lying person is at the feet.
    position = _first(d, "center", "centre")
    if position is None and "x" in d and "y" in d:
        position = (d["x"], d["y"], d.get("z", math.nan))
    if position is None:
        position = _first(d, "position", "pos", "xy", "xyz", "world")
    if label is None or position is None:
        return None
    label = str(label).strip().lower().replace(" ", "_")
    radius = d.get("radius", d.get("footprint_radius"))
    confidence = d.get("confidence", d.get("conf"))
    is_ground_truth = "name" in d and "id" in d and d.get("category") is not None
    return Pin(
        id=str(d["name"] if is_ground_truth else d.get("id", index)),
        label=label,
        x=float(position[0]),
        y=float(position[1]),
        z=float(position[2]) if len(position) > 2 else math.nan,
        confidence=math.nan if confidence is None else float(confidence),
        confirmed=bool(d.get("confirmed", True)),
        radius=None if radius is None else float(radius),
        polygon=_outline(d.get("footprint_xy", d.get("footprint"))),
        pose=str(d.get("pose") or ""),
        face_xy=_face_xy(d, label),
    )


def _outline(points) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(points, list) or len(points) < 3:
        return None
    if not all(isinstance(p, list | tuple) and len(p) >= 2 for p in points):
        return None
    return tuple((float(p[0]), float(p[1])) for p in points)


def _face_xy(d: dict, label: str) -> tuple[float, float] | None:
    """Where a person's face looks along the ground: the record's own ``face_xy``, else from asset, pose and yaw."""
    v = d.get("face_xy")
    if isinstance(v, list | tuple) and len(v) == 2:
        n = math.hypot(float(v[0]), float(v[1]))
        return (float(v[0]) / n, float(v[1]) / n) if n > 1e-9 else None
    if label != "person" or any(d.get(k) is None for k in ("asset", "pose", "yaw_deg")):
        return None
    return _face_from_pose(str(d["asset"]), str(d["pose"]), float(d["yaw_deg"]))


def _face_from_pose(asset: str, pose: str, yaw_deg: float) -> tuple[float, float] | None:
    from drone_lab.sar.people import pose_geometry

    try:
        face = pose_geometry(asset, pose).face  # before the yaw turns the posed character into the world
    except KeyError:  # a T-pose character: it faces -y when upright, and up or down when lying
        if pose not in ("standing", "upright"):
            return None
        face = (0.0, -1.0, 0.0)
    horizontal = math.hypot(face[0], face[1])
    if horizontal < FACE_MIN_HORIZONTAL:
        return None
    fx, fy = face[0] / horizontal, face[1] / horizontal
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return (c * fx - s * fy, s * fx + c * fy)


def footprints_from_pins(pins: Iterable[Pin], *, radii: dict[str, float] | None = None) -> list[Footprint]:
    """Footprints of the pinned objects: the exact outline when known, else a circle by class (``radii`` overrides
    :data:`DEFAULT_FOOTPRINT_RADII`). Classes with radius 0 are left out."""
    table = {**DEFAULT_FOOTPRINT_RADII, **(radii or {})}
    out = []
    for p in pins:
        radius = p.radius if p.radius is not None else table.get(p.label, DEFAULT_FOOTPRINT_RADIUS)
        if radius <= 0:
            continue
        if p.polygon is not None:
            radius = float(np.max(np.linalg.norm(np.asarray(p.polygon) - p.xy, axis=1)))
        out.append(Footprint(p.x, p.y, radius, p.label, polygon=p.polygon))
    return out


def select_goal_pin(pins: Iterable[Pin], pin_id: str) -> Pin | None:
    """The pin with this id, if there is one."""
    return next((p for p in pins if p.id == pin_id), None)


def infer_person_poses(pins: Iterable[Pin], z: np.ndarray, grid: GridSpec) -> list[Pin]:
    """Give the drone's person pins a pose, "lying" or "standing", by their height above the ground.

    The camera looks straight down, so the pin of a standing person sits on the upper body, 0.8-1.9 m up on the demo
    site, and that of a lying or sitting person at most 0.5 m up. Pins with a pose, without a height or without known
    ground around them stay as they are.
    """
    xs, ys = grid.cell_centers()
    out = []
    for p in pins:
        if p.label == "person" and not p.pose and math.isfinite(p.z):
            # the ground 1.2-2 m away, clear of the person; the lower quartile leaves out objects next to them
            r = np.hypot(xs[None, :] - p.x, ys[:, None] - p.y)
            ring = z[(r >= 1.2) & (r <= 2.0) & np.isfinite(z)]
            if ring.size:
                height = p.z - float(np.percentile(ring, 25))
                p = replace(p, pose="lying" if height < 0.7 else "standing")
        out.append(p)
    return out


def load_elevation(
    source: str | Path, grid_json: str | Path | None = None, *, layer: str = "mean"
) -> tuple[np.ndarray, GridSpec, str]:
    """``(elevation, grid, description)`` of a drone run.

    ``source`` is the folder of a survey run (``elevation_map.npy``) or of a ground-station report
    (``maps/elevation_<layer>.npy``), or a ``.npy`` file. ``grid_json`` replaces the grid file next to the map.
    """
    src = Path(source).expanduser()
    if (src / "elevation_map.npy").is_file():
        npy, grids = src / "elevation_map.npy", [src / "map_meta.json"]
    elif (src / "maps" / f"elevation_{layer}.npy").is_file():
        npy, grids = src / "maps" / f"elevation_{layer}.npy", [src / "maps" / "grid.json"]
    elif src.is_dir():
        raise FileNotFoundError(f"{src}: no elevation_map.npy (drone_lab) or maps/elevation_{layer}.npy (drone_gcs)")
    else:
        npy, grids = src, [src.parent / "map_meta.json", src.parent / "grid.json"]
    if grid_json is not None:
        grids = [Path(grid_json).expanduser()]
    grid_file = next((g for g in grids if g.is_file()), None)
    if grid_file is None:
        raise FileNotFoundError(f"no grid description for {npy} (map_meta.json / grid.json); pass grid_json")
    z = np.load(npy).astype(float)
    grid = _read_grid(grid_file)
    if z.shape != grid.shape:
        raise ValueError(f"{npy}: shape {z.shape} does not match the grid {grid.shape} from {grid_file}")
    return z, grid, f"drone map {npy}"


def _read_grid(path: Path) -> GridSpec:
    d = json.loads(path.read_text())
    for key in ("grid", "elevation_grid"):  # of a survey run, of a ground-station report
        if isinstance(d.get(key), dict):
            return GridSpec.from_dict(d[key])
    return GridSpec.from_dict(d)


def ground_truth_elevation(resolution: float) -> tuple[np.ndarray, GridSpec, str]:
    """``(elevation, grid, description)`` of the survey terrain itself, its apron included: the mean height of the
    simulator's mesh in every cell. Needs Isaac Lab's terrain generator, not the simulator."""
    from drone_lab.mapping import ground_truth_map
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    vertices, faces = generate_terrain_mesh(SURVEY_TERRAIN_CFG)
    lo, hi = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    grid = GridSpec.from_bounds(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), resolution)
    z, _ = ground_truth_map(vertices, faces, grid)
    return z, grid, f"terrain ground truth (seed {SURVEY_TERRAIN_CFG.seed}, {resolution} m cells)"


def on_map(grid: GridSpec, xy: Sequence[float] | np.ndarray) -> bool:
    """Whether the world point ``xy`` [m] lies on the grid."""
    _, _, inside = grid.cell_index(xy[0], xy[1])
    return bool(inside)


def survey_site_bounds(terrain_cfg: TerrainGeneratorCfg | None = None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Bounds ``(x_min, x_max, y_min, y_max)`` [m] of the terrain the drone surveys, and of the whole site with the
    apron around it. None takes the survey terrain."""
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, terrain_area

    cfg = SURVEY_TERRAIN_CFG if terrain_cfg is None else terrain_cfg
    terrain = terrain_area(cfg)
    return terrain.as_tuple(), terrain.inset(-cfg.border_width).as_tuple()


def extend_with_apron(
    z: np.ndarray, grid: GridSpec, terrain: Sequence[float], site: Sequence[float], *, height: float = 0.0
) -> tuple[np.ndarray, GridSpec, np.ndarray]:
    """Grow a map to the whole ``site`` and fill in the apron, the flat border around the ``terrain``.

    The landing pad lies on the apron, where a drone map ends or has gaps. Cells the drone measured stay as they are,
    and terrain it did not see stays unknown. The bounds are ``(x_min, x_max, y_min, y_max)`` [m]. Returns the new
    map, its grid and a mask of the cells that got the apron's ``height``.
    """
    tx0, tx1, ty0, ty1 = terrain
    sx0, sx1, sy0, sy1 = site
    res = grid.resolution
    eps = 1e-9
    # whole cells on each side, so the map's own cells keep their place
    west = max(0, math.ceil((grid.x_min - sx0) / res - eps))
    east = max(0, math.ceil((sx1 - grid.x_max) / res - eps))
    south = max(0, math.ceil((grid.y_min - sy0) / res - eps))
    north = max(0, math.ceil((sy1 - grid.y_max) / res - eps))
    new = GridSpec(
        grid.x_min - west * res, grid.y_min - south * res, res, grid.nx + west + east, grid.ny + south + north
    )
    out = carry_to_grid(np.asarray(z, dtype=float), grid, new, np.nan)

    # the apron: cells entirely inside the site and entirely off the terrain
    xs, ys = new.cell_centers()
    x0, x1, y0, y1 = xs - 0.5 * res, xs + 0.5 * res, ys - 0.5 * res, ys + 0.5 * res
    in_site_x = (x0 >= sx0 - eps) & (x1 <= sx1 + eps)
    in_site_y = (y0 >= sy0 - eps) & (y1 <= sy1 + eps)
    off_terrain_x = (x1 <= tx0 + eps) | (x0 >= tx1 - eps)
    off_terrain_y = (y1 <= ty0 + eps) | (y0 >= ty1 - eps)
    on_apron = (in_site_y[:, None] & in_site_x) & (off_terrain_y[:, None] | off_terrain_x)
    filled = np.isnan(out) & on_apron
    out[filled] = height
    return out, new, filled


def carry_to_grid(values: np.ndarray, grid: GridSpec, new_grid: GridSpec, fill: float | bool) -> np.ndarray:
    """Copy a per-cell array to a larger grid with the same cells, such as the one of :func:`extend_with_apron`.
    The cells ``grid`` does not have get ``fill``."""
    if values.shape != grid.shape:
        raise ValueError(f"array shape {values.shape} does not match the grid {grid.shape}")
    res = grid.resolution
    west = round((grid.x_min - new_grid.x_min) / res)
    south = round((grid.y_min - new_grid.y_min) / res)
    same_cells = (
        math.isclose(new_grid.resolution, res)
        and math.isclose(new_grid.x_min + west * res, grid.x_min, abs_tol=1e-6 * res)
        and math.isclose(new_grid.y_min + south * res, grid.y_min, abs_tol=1e-6 * res)
    )
    contained = west >= 0 and south >= 0 and west + grid.nx <= new_grid.nx and south + grid.ny <= new_grid.ny
    if not (same_cells and contained):
        raise ValueError(f"{new_grid} does not contain the cells of {grid}")
    out = np.full(new_grid.shape, fill, dtype=values.dtype)
    out[south : south + grid.ny, west : west + grid.nx] = values
    return out


def load_surface(report_dir: str | Path, grid: GridSpec) -> np.ndarray | None:
    """Highest point the drone's camera saw in each cell [m], from the folder of a ground-station report whose
    elevation map has the grid ``grid``. NaN where it saw nothing; None when the report has no such map."""
    path = Path(report_dir).expanduser() / "maps" / "surface_max.npy"
    if not path.is_file():
        return None
    surface = np.load(path).astype(float)
    if surface.shape != grid.shape:
        raise ValueError(f"{path}: shape {surface.shape} does not match the elevation grid {grid.shape}")
    return surface


def surface_obstacles(elevation: np.ndarray, surface: np.ndarray, min_height_m: float = 0.2) -> np.ndarray:
    """Cells where something stands on the terrain, pinned or not: the surface map is more than ``min_height_m`` above
    the elevation map, which holds the bare terrain. False where one of the two is unknown."""
    if surface.shape != elevation.shape:
        raise ValueError(f"surface shape {surface.shape} does not match the elevation {elevation.shape}")
    known = np.isfinite(elevation) & np.isfinite(surface)
    return known & (surface - elevation > min_height_m)
