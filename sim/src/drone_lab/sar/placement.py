"""Put objects on the terrain: on flat ground, next to but not into each other.

An object rests on the highest terrain point under its footprint, so no block or stair pokes into it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .assets import UNLABELED, AssetSpec
from .camera import quat_xyzw_to_matrix
from .people import POSES

if TYPE_CHECKING:
    from .scenario import ScenarioCfg, TerrainSite

OBJECTS_SUBPATH = "objects"  # objects are spawned at <site prim>/objects/<name>
BUILDING_TILES = ("blocks", "stairs")  # the terrain tiles that stand for collapsed buildings

# How much the terrain under the footprint may vary, and how much room around the footprint counts [m].
_FLAT_TOL = {
    "person_standing": 0.15,
    "person_lying": 0.12,
    "vehicle": 0.12,
    "crate": 0.10,
    "barrel": 0.10,
    "pallet": 0.08,
    "landing_pad": 0.08,
    "cone": 0.15,
    UNLABELED: 0.5,
}
_CLEARANCE = {"vehicle": 0.25, "person_lying": 0.15, "person_standing": 0.1}
_DEFAULT_CLEARANCE = 0.05

_NEAR_STEP = 0.6  # a step is terrain this much higher than the person's ground [m] ...
_NEAR_RING = (0.35, 0.8, 1.3)  # ... at one of these distances from the person's footprint [m]


@dataclass
class SceneObject:
    """One placed object, in world coordinates [m] with z up."""

    name: str
    category: str  # semantic class, or "tree"
    asset: str  # key in ASSETS, or "landing_pad"
    position: tuple[float, float, float]  # of the asset's origin
    quat_xyzw: tuple[float, float, float, float]
    yaw: float  # [rad]
    pose: str  # "upright", "standing", "lying_face_up", "lying_face_down" or a key of people.POSES
    scale: float  # size multiplier, without the unit scale
    unit_scale: float  # metres per unit of the USD file
    center: tuple[float, float, float]  # of the posed box
    half_extents: tuple[float, float, float]  # of the posed box, along its own axes
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    footprint_xy: list[list[float]]  # four corners, counter-clockwise
    ground_z: float
    ground_spread: float  # highest minus lowest terrain under the object [m]
    labeled: bool
    in_area: bool
    near_block: bool = False  # a person whose step belongs to a collapsed building
    group: str | None = None  # objects of one group may stand closer together
    near_step: bool = False  # a person next to a step of at least 0.6 m

    @property
    def radius(self) -> float:
        """Radius of the circle around the footprint [m]."""
        return float(math.hypot(self.half_extents[0], self.half_extents[1]))

    def prim_path(self, site_prim_path: str = "/World/sar") -> str:
        return f"{site_prim_path}/{OBJECTS_SUBPATH}/{self.name}"


def pose_family(pose: str) -> str:
    """``lying``, ``sitting`` or ``standing`` (which includes walking)."""
    if pose.startswith("lying"):
        return "lying"
    return "sitting" if pose.startswith("sitting") else "standing"


def pose_quaternion(pose: str) -> np.ndarray:
    """Rotation (x, y, z, w) that puts an asset into ``pose``, before its yaw.

    The characters face -Y, so -90 deg about X lays them on their back. Natural poses are part of the mesh.
    """
    if pose in ("upright", "standing") or pose in POSES:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if pose == "lying_face_up":
        return np.array([-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    if pose == "lying_face_down":
        return np.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    raise ValueError(f"unknown pose {pose!r}")


def yaw_quaternion(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def box_corners(lo, hi) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)


def _grid(lo, hi, clear: float, step: float) -> np.ndarray:
    """xy points at most ``step`` apart on the rectangle ``lo``..``hi`` grown by ``clear``, corners included."""
    nx, ny = (max(2, math.ceil((hi[i] - lo[i] + 2 * clear) / step) + 1) for i in (0, 1))
    u, v = np.meshgrid(
        np.linspace(lo[0] - clear, hi[0] + clear, nx), np.linspace(lo[1] - clear, hi[1] + clear, ny), indexing="ij"
    )
    return np.column_stack([u.ravel(), v.ravel()])


class Candidate(NamedTuple):
    """An asset in a pose, with the centre of its footprint at (x, y)."""

    spec: AssetSpec
    pose: str
    yaw: float
    scale: float
    x: float
    y: float

    @property
    def rule(self) -> str:
        """Which entry of the tables at the top applies."""
        if self.spec.category != "person":
            return self.spec.category
        return "person_lying" if pose_family(self.pose) == "lying" else "person_standing"

    def footprint(self, hx: float, hy: float, step: float = 0.1) -> np.ndarray:
        """Grid of world points on the turned rectangle with half sizes ``hx``, ``hy``."""
        rz = quat_xyzw_to_matrix(yaw_quaternion(self.yaw))[:2, :2]
        return _grid((-hx, -hy), (hx, hy), 0.0, step) @ rz.T + np.array([self.x, self.y])

    def footprint_corners(self, hx: float, hy: float) -> np.ndarray:
        """The four corners of that rectangle, counter-clockwise."""
        corners = self.footprint(hx, hy, step=math.inf)
        return corners[np.argsort(np.arctan2(corners[:, 1] - self.y, corners[:, 0] - self.x))]


class PosedBox(NamedTuple):
    """An asset's box after pose and yaw, relative to the asset's origin."""

    quat: np.ndarray
    half: np.ndarray  # along the box's own axes
    center: np.ndarray
    corners: np.ndarray
    bottom: float  # height of the part that rests on the ground


def _posed_box(c: Candidate) -> PosedBox:
    q_pose, q_yaw = pose_quaternion(c.pose), yaw_quaternion(c.yaw)
    quat = _quat_mul(q_yaw, q_pose)
    corners = box_corners(c.spec.bbox_min, c.spec.bbox_max) * c.scale
    posed = corners @ quat_xyzw_to_matrix(q_pose).T
    lo, hi = posed.min(axis=0), posed.max(axis=0)
    return PosedBox(
        quat=quat,
        half=0.5 * (hi - lo),
        center=quat_xyzw_to_matrix(q_yaw) @ (0.5 * (hi + lo)),
        corners=corners @ quat_xyzw_to_matrix(quat).T,
        bottom=0.0 if c.spec.category == UNLABELED else float(lo[2]),  # a tree stands on its origin
    )


def _person_parts(lo, hi) -> tuple[tuple, tuple, tuple, tuple]:
    """Corners of a T-pose character's body and arms: (body low, body high, arms low, arms high)."""
    height = hi[2] - lo[2]
    return (
        (max(lo[0], -0.25), lo[1], lo[2]),
        (min(hi[0], 0.25), hi[1], hi[2]),
        (lo[0], lo[1], lo[2] + 0.74 * height),
        (hi[0], hi[1], lo[2] + 0.88 * height),
    )


def _floats(values) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


class Placer:
    """Tries random places until one follows the rules, and keeps the list of placed objects."""

    def __init__(self, site: TerrainSite, cfg: ScenarioCfg, rng: np.random.Generator):
        self.site = site
        self.cfg = cfg
        self.rng = rng
        self.objects: list[SceneObject] = []
        self.flight_z = site.flight_z(cfg.survey_clearance, cfg.survey_spacing)
        self.keepout: list[tuple[float, float, float]] = []  # circles (x, y, radius) that stay empty

    def of_category(self, category: str) -> list[SceneObject]:
        return [o for o in self.objects if o.category == category]

    def place_random(
        self,
        specs: Sequence[AssetSpec],
        *,
        pose: str = "upright",
        region: str = "area",
        group: str | None = None,
        near: tuple[float, float, float] | None = None,
        require_near_step: bool = False,
        gap: float | None = None,
        tries: int | None = None,
    ) -> SceneObject | None:
        """Place one of ``specs`` at random in the "area", on the "border", or in the circle ``near`` (x, y, radius)."""
        for _ in range(tries or self.cfg.max_tries):
            spec = self._pick(specs)
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            scale = float(self.rng.uniform(*spec.scale_range))
            if near is None:
                x, y = self._sample_xy(region)
            else:
                angle, distance = self.rng.uniform(-math.pi, math.pi), near[2] * math.sqrt(self.rng.uniform())
                x, y = near[0] + distance * math.cos(angle), near[1] + distance * math.sin(angle)
            candidate = Candidate(spec, pose, yaw, scale, x, y)
            obj = self.try_place(candidate, region=region, group=group, require_near_step=require_near_step, gap=gap)
            if obj is not None:
                return obj
        return None

    def _pick(self, specs: Sequence[AssetSpec]) -> AssetSpec:
        weights = np.array([s.weight for s in specs], dtype=float)
        return specs[int(self.rng.choice(len(specs), p=weights / weights.sum()))]

    def _sample_xy(self, region: str) -> tuple[float, float]:
        """A random point of the survey area or of the border around it, 1 m from the edge."""
        x0, x1, y0, y1 = self.site.area.as_tuple() if region == "area" else self.site.bounds
        while True:
            x = float(self.rng.uniform(x0 + 1.0, x1 - 1.0))
            y = float(self.rng.uniform(y0 + 1.0, y1 - 1.0))
            if region == "area" or not self._near_area(x, y):
                return x, y

    def try_place(
        self,
        c: Candidate,
        *,
        region: str = "area",
        group: str | None = None,
        require_near_step: bool = False,
        gap: float | None = None,
    ) -> SceneObject | None:
        """Place an object where the candidate says, or return None if a rule forbids it.

        ``region`` is where it may stand: in the survey "area", on the "border" around it, or "any".
        """
        box = _posed_box(c)
        hx, hy, _ = _floats(box.half)
        radius = math.hypot(hx, hy)
        if c.spec.category == UNLABELED:
            radius *= 0.6  # a tree may overhang its neighbours
        if not self._inside_region(region, c, hx, hy):
            return None
        if not self.is_free(c.x, c.y, radius, group=group, gap=gap):
            return None

        position = np.array([c.x - box.center[0], c.y - box.center[1], 0.0])
        ground_and_spread = self._ground_under(c, box, position)
        if ground_and_spread is None:
            return None
        ground, spread = ground_and_spread
        position[2] = ground - box.bottom
        z = box.corners[:, 2] + position[2]
        if c.spec.category == UNLABELED and z.max() > self.flight_z - self.cfg.tree_top_margin:
            return None
        center = position + box.center
        center[2] = 0.5 * (z.min() + z.max())

        obj = self.make_object(c, box, position, center, ground, spread, group=group)
        if require_near_step and not obj.near_step:
            return None
        self.objects.append(obj)
        return obj

    def make_object(
        self,
        c: Candidate,
        box: PosedBox,
        position: np.ndarray,
        center: np.ndarray,
        ground: float,
        spread: float,
        *,
        group: str | None = None,
        name: str | None = None,
    ) -> SceneObject:
        """The record of an object with its origin at ``position`` and its box around ``center``."""
        category = c.spec.category
        hx, hy, hz = _floats(box.half)
        corners = box.corners + position
        near_step, near_block = self._near_step(c, hx, hy, ground) if category == "person" else (False, False)
        return SceneObject(
            name=name or f"{category}_{len(self.of_category(category)):02d}",
            category=category,
            asset=c.spec.key,
            position=_floats(position),
            quat_xyzw=_floats(box.quat),
            yaw=float(c.yaw),
            pose=c.pose,
            scale=float(c.scale),
            unit_scale=float(c.spec.meters_per_unit),
            center=_floats(center),
            half_extents=(hx, hy, hz),
            aabb_min=_floats(corners.min(axis=0)),
            aabb_max=_floats(corners.max(axis=0)),
            footprint_xy=c.footprint_corners(hx, hy).tolist(),
            ground_z=ground,
            ground_spread=spread,
            labeled=category != UNLABELED,
            in_area=bool(self.site.area.contains(np.array([[c.x, c.y]]))[0]),
            near_block=near_block,
            group=group,
            near_step=near_step,
        )

    def is_free(
        self,
        x: float,
        y: float,
        radius: float,
        group: str | None = None,
        gap: float | None = None,
        ignore: SceneObject | None = None,
    ) -> bool:
        """Is there room for a circle? ``gap`` is the free distance to others (None: ``cfg.gap``)."""
        gap = self.cfg.gap if gap is None else gap
        for o in self.objects:
            if o is ignore:
                continue
            needed = self.cfg.cluster_gap if group is not None and o.group == group else gap
            if math.hypot(o.center[0] - x, o.center[1] - y) < o.radius + radius + needed:
                return False
        return all(math.hypot(kx - x, ky - y) >= kr + radius for kx, ky, kr in self.keepout)

    def inside_area(self, c: Candidate, hx: float, hy: float) -> bool:
        """Is the footprint inside the survey area, with the margin of labelled objects?"""
        x, y = c.footprint_corners(hx, hy).T
        a, m = self.site.area, self.cfg.area_margin
        inside_x = x.min() >= a.x_min + m and x.max() <= a.x_max - m
        return bool(inside_x and y.min() >= a.y_min + m and y.max() <= a.y_max - m)

    def _inside_region(self, region: str, c: Candidate, hx: float, hy: float) -> bool:
        if region == "area":
            return self.inside_area(c, hx, hy)
        if region == "border" and self._near_area(c.x, c.y):
            return False
        margin = 0.3 if region == "border" else 0.1
        return all(self.site.in_bounds(x, y, margin) for x, y in c.footprint_corners(hx, hy))

    def _near_area(self, x: float, y: float) -> bool:
        return bool(self.site.area.inset(-0.5).contains(np.array([[x, y]]))[0])

    def _near_step(self, c: Candidate, hx: float, hy: float, ground: float) -> tuple[bool, bool]:
        """Is a person next to a step, and is that step part of a collapsed building?"""
        clear = _CLEARANCE[c.rule]
        ring = np.concatenate([c.footprint(hx + clear + d, hy + clear + d, step=0.25) for d in _NEAR_RING])
        high = self.site.heights(ring) >= ground + _NEAR_STEP
        at_building = any(self.site.tile_of(float(x), float(y)) in BUILDING_TILES for x, y in ring[high])
        return bool(np.any(high)), at_building

    def _ground_under(self, c: Candidate, box: PosedBox, origin: np.ndarray) -> tuple[float, float] | None:
        """Height and unevenness of the ground an object rests on [m], or None where it cannot stand."""
        clear = _CLEARANCE.get(c.rule, _DEFAULT_CLEARANCE)
        if c.spec.category == UNLABELED:
            points = c.footprint(0.4, 0.4)  # the trunk
        elif c.spec.category == "person":
            # A person in a T-pose touches the ground along a cross, not with the corners of the box.
            body_lo, body_hi, arms_lo, arms_hi = _person_parts(c.spec.bbox_min, c.spec.bbox_max)
            points = self.posed_box_points(body_lo, body_hi, c.pose, c.yaw, c.scale, origin[:2], 0.05)
            arms = self.posed_box_points(arms_lo, arms_hi, c.pose, c.yaw, c.scale, origin[:2], clear)
            if c.rule == "person_lying":
                points = np.concatenate([points, arms])
        else:
            points = c.footprint(box.half[0] + clear, box.half[1] + clear)

        z = self.site.heights(points)
        if np.any(np.isnan(z)):
            return None
        ground, spread = float(z.max()), float(z.max() - z.min())
        if spread > _FLAT_TOL[c.rule]:
            return None
        if c.rule == "person_standing":  # nothing may reach the outstretched arms, about 1.3 m up
            under_arms = self.site.heights(arms)
            if np.any(np.isnan(under_arms)) or float(under_arms.max()) > ground + 1.0:
                return None
        if c.spec.category == UNLABELED:
            ground = float(np.median(z))
        return ground, spread

    @staticmethod
    def posed_box_points(lo, hi, pose, yaw, scale, origin_xy, clear=0.0) -> np.ndarray:
        """Grid of world points under a box of an asset whose origin is at ``origin_xy``."""
        posed = box_corners(lo, hi) * scale @ quat_xyzw_to_matrix(pose_quaternion(pose)).T
        rz = quat_xyzw_to_matrix(yaw_quaternion(yaw))[:2, :2]
        return _grid(posed.min(axis=0), posed.max(axis=0), clear, step=0.1) @ rz.T + np.asarray(origin_xy)
