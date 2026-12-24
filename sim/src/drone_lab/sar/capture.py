"""What the detector dataset shows: drone views, light and ground of every frame, and the wider camera (numpy only)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..paths import Area, cumulative_length, lawnmower, point_at_arclength
from .assets import CLASSES, GROUND_MATERIALS
from .camera import SAR_CAMERA, CameraSpec
from .scenario import Scenario, TerrainSite

SUN_AZIMUTH_DEG = 136.0  # of the sun in the sky image, counter-clockwise from +X
SUN_INTENSITY = 2000.0
SKY_INTENSITY = 800.0

TERRAIN_LOOKS = ("grass", "soil", "gravel", "concrete")  # ground materials on the terrain mesh


@dataclass(frozen=True)
class View:
    """Pose of the drone (``base_link``) in the world, in metres and radians."""

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    agl: float  # height above the ground under the drone
    kind: str  # "object" (aimed at the target), "site" (anywhere) or "mission" (on the survey path)
    target: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("x", "y", "z", "agl"):
            d[key] = round(d[key], 3)
        for key in ("roll", "pitch", "yaw"):
            d[key] = round(d[key], 5)
        return d


@dataclass(frozen=True)
class Lighting:
    """Sun and sky of one frame. The defaults are the light of the missions."""

    sun_azimuth_deg: float = SUN_AZIMUTH_DEG
    sun_elevation_deg: float = 43.0  # as in the sky image, which can only be turned
    sun_intensity: float = SUN_INTENSITY
    sky_intensity: float = SKY_INTENSITY
    sun_color: tuple[float, float, float] = (1.0, 0.96, 0.9)
    name: str = "default"

    @property
    def sky_rotation_deg(self) -> float:
        """Turns the sky so that the sun in its image stays where the light comes from."""
        return self.sun_azimuth_deg - SUN_AZIMUTH_DEG

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class GroundLook:
    """Which material each part of the terrain gets, and factors on the materials' brightness and texture scale."""

    materials: dict[str, str] = field(default_factory=lambda: {k: k for k in TERRAIN_LOOKS})
    brightness: dict[str, float] = field(default_factory=lambda: dict.fromkeys(TERRAIN_LOOKS, 1.0))
    texture_scale: dict[str, float] = field(default_factory=lambda: dict.fromkeys(TERRAIN_LOOKS, 1.0))
    name: str = "default"

    def albedo_brightness(self, material: str) -> float:
        base = GROUND_MATERIALS[material].albedo_brightness
        return (1.0 if base is None else base) * self.brightness[material]

    def scaled_texture(self, material: str) -> float:
        return GROUND_MATERIALS[material].texture_scale * self.texture_scale[material]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "materials": dict(self.materials),
            "brightness": {k: round(v, 3) for k, v in self.brightness.items()},
            "texture_scale": {k: round(v, 3) for k, v in self.texture_scale.items()},
        }


def footprint_radius(agl: float) -> float:
    """Distance on flat ground from the image centre to an image corner, ``agl`` metres below the camera."""
    return agl * math.hypot(0.5 * SAR_CAMERA.width, 0.5 * SAR_CAMERA.height) / SAR_CAMERA.focal_px


def random_tilt(rng: np.random.Generator, max_tilt_deg: float) -> tuple[float, float]:
    """Roll and pitch [rad] of a tilt of at most ``max_tilt_deg`` in any direction."""
    tilt = math.radians(float(rng.uniform(0.0, max_tilt_deg)))
    direction = float(rng.uniform(-math.pi, math.pi))
    return tilt * math.cos(direction), tilt * math.sin(direction)


def object_weights(scenario: Scenario) -> np.ndarray:
    """How often to aim at each labelled object: rare classes and people more than their share."""
    objs = scenario.labeled()
    counts = {c: sum(1 for o in objs if o.category == c) for c in CLASSES}
    w = np.array([1.0 / math.sqrt(counts[o.category]) for o in objs])
    w *= np.array([1.5 if o.category == "person" else 1.0 for o in objs])
    return w / w.sum()


def _above_trees(scenario: Scenario, x: float, y: float, z: float) -> float:
    """``z``, raised to 1.5 m above any tree the drone would be in."""
    for o in scenario.objects:
        is_tree = not o.labeled
        if is_tree and math.hypot(x - o.center[0], y - o.center[1]) < o.radius + 1.0:
            z = max(z, float(o.aabb_max[2]) + 1.5)
    return z


def sample_views(
    scenario: Scenario,
    site: TerrainSite,
    n: int,
    rng: np.random.Generator,
    agl: tuple[float, float] = (5.0, 12.0),
    max_tilt_deg: float = 15.0,
    object_fraction: float = 0.65,
) -> list[View]:
    """``n`` random views with any heading, ``object_fraction`` of them aimed at a labelled object.

    The target lands anywhere in the image or up to 10 % past its edges, because the detector also has to learn
    objects that are cut off.
    """
    objs = scenario.labeled()
    weights = object_weights(scenario) if objs else None
    x0, x1, y0, y1 = site.bounds
    ax0, ax1, ay0, ay1 = scenario.area
    views = []
    for _ in range(n):
        h = float(rng.uniform(*agl))
        roll, pitch = random_tilt(rng, max_tilt_deg)
        yaw = float(rng.uniform(-math.pi, math.pi))
        if objs and rng.uniform() < object_fraction:
            target = objs[int(rng.choice(len(objs), p=weights))]
            # offset of the target from the image centre on the ground; the image itself spans -0.5 to 0.5
            gsd = h / SAR_CAMERA.focal_px
            du = float(rng.uniform(-0.6, 0.6)) * SAR_CAMERA.width * gsd
            dv = float(rng.uniform(-0.6, 0.6)) * SAR_CAMERA.height * gsd
            # image up is the drone's nose (+X), image right its right side (-Y)
            c, s = math.cos(yaw), math.sin(yaw)
            x = target.center[0] - (dv * c + du * s)
            y = target.center[1] - (dv * s - du * c)
            kind, name = "object", target.name
        else:
            x = float(rng.uniform(ax0 - 4.0, ax1 + 4.0))
            y = float(rng.uniform(ay0 - 4.0, ay1 + 4.0))
            kind, name = "site", None
        # far enough inside the site that only the corners of a high view can show the void beyond the terrain
        inset = 0.75 * footprint_radius(h)
        x = float(np.clip(x, x0 + inset, x1 - inset))
        y = float(np.clip(y, y0 + inset, y1 - inset))
        ground = site.height(x, y)
        z = _above_trees(scenario, x, y, ground + h)
        views.append(View(x, y, z, roll, pitch, yaw, z - ground, kind, name))
    return views


def mission_views(
    scenario: Scenario,
    site: TerrainSite,
    step: float,
    rng: np.random.Generator,
    max_tilt_deg: float = 4.0,
    yaw_sigma_deg: float = 2.0,
) -> list[View]:
    """What a mission sees: a view every ``step`` metres of the survey, with the small tilts of a flight."""
    path = lawnmower(Area(*scenario.area), scenario.cfg.survey_spacing, scenario.flight_z)
    s_cum = cumulative_length(path)
    views = []
    for point in point_at_arclength(path, s_cum, np.arange(0.0, s_cum[-1], step)):
        x, y, z = (float(v) for v in point)
        roll, pitch = random_tilt(rng, max_tilt_deg)
        yaw = math.radians(float(rng.normal(0.0, yaw_sigma_deg)))
        views.append(View(x, y, z, roll, pitch, yaw, z - site.height(x, y), "mission"))
    return views


def sample_lighting(
    rng: np.random.Generator, default_fraction: float = 0.3, overcast_fraction: float = 0.15
) -> Lighting:
    """The light of the missions, an overcast sky, or a sun from another side with another strength."""
    u = float(rng.uniform())
    if u < default_fraction:
        return Lighting()
    warm = float(rng.uniform(0.0, 1.0))
    color = (1.0, 1.0 - 0.08 * warm, 1.0 - 0.2 * warm)
    azimuth = float(rng.uniform(0.0, 360.0))
    if u < default_fraction + overcast_fraction:
        name, sun_range, sky_range = "overcast", (0.1, 0.3), (1.2, 1.6)
    else:
        name, sun_range, sky_range = "sun", (0.7, 1.3), (0.7, 1.3)
    return Lighting(
        sun_azimuth_deg=azimuth,
        sun_intensity=SUN_INTENSITY * float(rng.uniform(*sun_range)),
        sky_intensity=SKY_INTENSITY * float(rng.uniform(*sky_range)),
        sun_color=color,
        name=name,
    )


def sample_ground_look(rng: np.random.Generator, swap_fraction: float = 0.5) -> GroundLook:
    """Random tints and texture scales; in ``swap_fraction`` of the cases the materials also change places."""
    looks = list(TERRAIN_LOOKS)
    swapped = bool(rng.uniform() < swap_fraction)
    order = [looks[i] for i in rng.permutation(len(looks))] if swapped else looks
    return GroundLook(
        materials=dict(zip(looks, order, strict=True)),
        brightness={k: float(rng.uniform(0.8, 1.2)) for k in looks},
        texture_scale={k: float(rng.uniform(0.8, 1.25)) for k in looks},
        name="swapped" if swapped else "tinted",
    )


def padded_spec(spec: CameraSpec, pad_x: int, pad_y: int) -> CameraSpec:
    """The same camera with ``pad`` more pixels on every side: its centre crop is exactly the image of ``spec``."""
    return replace(spec, width=spec.width + 2 * pad_x, height=spec.height + 2 * pad_y)


def crop(image: np.ndarray, pad_x: int, pad_y: int) -> np.ndarray:
    """The mission camera's image out of a padded one."""
    return image[pad_y : pad_y + SAR_CAMERA.height, pad_x : pad_x + SAR_CAMERA.width]


def unclipped_boxes(seg_padded: np.ndarray, pad_x: int, pad_y: int) -> dict[int, tuple[int, int, int, int]]:
    """Full boxes (x0, y0, x1, y1) of the instances that the edge of the crop cuts, by instance id.

    Inclusive pixels of the crop, so they may lie outside it. An instance that reaches the edge of the padded image
    is cut there too, and its box is a lower bound.
    """
    seg = seg_padded.reshape(seg_padded.shape[:2])
    inner = crop(seg, pad_x, pad_y)
    edge = np.unique(np.concatenate([inner[0], inner[-1], inner[:, 0], inner[:, -1]]))
    boxes = {}
    for i in edge.tolist():
        rows = np.flatnonzero((seg == i).any(axis=1))
        cols = np.flatnonzero((seg == i).any(axis=0))
        boxes[i] = (int(cols[0]) - pad_x, int(rows[0]) - pad_y, int(cols[-1]) - pad_x, int(rows[-1]) - pad_y)
    return boxes
