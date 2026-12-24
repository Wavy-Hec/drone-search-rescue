"""Give the people of a site a natural pose, and add the responders.

A posed person rests on the parts that touch a flat floor (back, seat, feet). The height map of the body's under-side
(:mod:`drone_lab.sar.people`) tells where they are.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from .assets import ASSETS, AssetSpec
from .camera import quat_xyzw_to_matrix
from .people import CELL, RESPONDER_TAGS, pose_geometry, variants
from .placement import Candidate, Placer, PosedBox, SceneObject, box_corners, pose_family, yaw_quaternion

RESPONDER_GROUP = "responders"
RESPONDER_ASSETS = (  # the characters in uniform
    "female_medical_01",
    "male_medical_01",
    "female_police_01",
    "female_police_02",
    "female_police_03",
    "male_police_04",
)

# What the people who lie or stand in the T-pose layout do instead, with probabilities.
_VICTIM_MIX = {
    "lying": {"lying": 0.4, "on side": 0.35, "sitting": 0.25},
    "standing": {"waving": 0.65, "sitting": 0.35},
}

_SUPPORT = 0.02  # squares of the under-side up to this height carry the body [m]
_SUPPORT_GAP = {"lying": 0.06, "sitting": 0.05, "standing": 0.05}  # how far the ground may drop under them [m]
_SUPPORT_LIFT = 0.01  # at least one of them has to be this close to the ground [m]
_RIM_GRAZE = 0.01  # the rim of a square may reach this far into the body, or bodies float on slopes [m]

_TURNS = [k * math.pi / 4 for k in range(8)]


class Rest(NamedTuple):
    """How a posed person rests on the terrain [m]."""

    ground: float  # height of the lowest point of the body
    gap: float  # largest drop of the ground under the parts that carry the body
    lift: float  # smallest height of those parts above the ground
    spread: float  # highest minus lowest terrain under the body


def rest_on_terrain(placer: Placer, c: Candidate) -> Rest | None:
    """Lower a posed person until it touches the terrain. None if it lies partly outside the terrain."""
    geo = pose_geometry(c.spec.key, c.pose)
    under = geo.underside * c.scale
    nx, ny = under.shape
    # Sample the terrain at the centre, corners and edge midpoints of every square.
    half = 0.5 * CELL * c.scale
    ii, jj = np.meshgrid(np.arange(2 * nx + 1), np.arange(2 * ny + 1), indexing="ij")
    local = np.column_stack([geo.origin[0] * c.scale + ii.ravel() * half, geo.origin[1] * c.scale + jj.ravel() * half])
    cos, sin = math.cos(c.yaw), math.sin(c.yaw)
    world = local @ np.array([[cos, sin], [-sin, cos]]) + np.array([c.x, c.y])
    terrain = placer.site.heights(world).reshape(ii.shape)
    if np.any(np.isnan(terrain)):
        return None
    center = terrain[1::2, 1::2]
    highest = np.max([terrain[i : i + 2 * nx : 2, j : j + 2 * ny : 2] for i in range(3) for j in range(3)], axis=0)

    body = ~np.isnan(under)
    ground = float(max(np.max(center[body] - under[body]), np.max(highest[body] - under[body]) - _RIM_GRAZE))
    support = body & (np.nan_to_num(under, nan=np.inf) <= _SUPPORT * c.scale)
    return Rest(
        ground=ground,
        gap=float(np.max(ground - center[support])),
        lift=float(np.min(ground + under[support] - highest[support])),
        spread=float(center[body].max() - center[body].min()),
    )


def _misfit(rest: Rest, pose: str) -> float:
    """How far a person is from resting well on the ground [m]; fine up to 0."""
    return max(rest.gap - _SUPPORT_GAP[pose_family(pose)], rest.lift - _SUPPORT_LIFT)


def _half_size(spec: AssetSpec, pose: str, scale: float) -> tuple[float, float]:
    geo = pose_geometry(spec.key, pose)
    return 0.5 * scale * (geo.bbox_max[0] - geo.bbox_min[0]), 0.5 * scale * (geo.bbox_max[1] - geo.bbox_min[1])


def _posed_object(placer: Placer, c: Candidate, rest: Rest, name: str | None, group: str | None) -> SceneObject:
    geo = pose_geometry(c.spec.key, c.pose)
    lo, hi = np.asarray(geo.bbox_min) * c.scale, np.asarray(geo.bbox_max) * c.scale
    half = 0.5 * (hi - lo)
    quat = yaw_quaternion(c.yaw)
    box = PosedBox(
        quat=quat,
        half=half,
        center=np.array([0.0, 0.0, half[2]]),
        corners=box_corners(lo, hi) @ quat_xyzw_to_matrix(quat).T,
        bottom=0.0,
    )
    position = np.array([c.x, c.y, rest.ground])
    return placer.make_object(c, box, position, position + box.center, rest.ground, rest.spread, group=group, name=name)


def _direction_to_step(placer: Placer, person: SceneObject) -> tuple[np.ndarray, float] | None:
    """Unit vector and distance [m] to the nearest terrain at least 0.5 m above the person, within 2.5 m."""
    angles = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    distances = np.arange(0.3, 2.5 + 1e-9, 0.1)
    d, a = (v.ravel() for v in np.meshgrid(distances, angles, indexing="ij"))  # sorted by distance
    points = np.column_stack([person.center[0] + d * np.cos(a), person.center[1] + d * np.sin(a)])
    high = np.nonzero(placer.site.heights(points) >= person.ground_z + 0.5)[0]
    if len(high) == 0:
        return None
    nearest = int(high[0])
    return np.array([math.cos(a[nearest]), math.sin(a[nearest])]), float(d[nearest])


def repose(placer: Placer, old: SceneObject, rng: np.random.Generator, variant: int) -> SceneObject:
    """A victim in a natural pose at the place of the T-pose person ``old``.

    The drawn pose comes first, then the others of the mix. If none rests well there, the victim moves up to 1 m away.
    If that fails too, the best fit has to do. ``variant`` picks the mirror image or clip frame of every pose.
    """
    spec = ASSETS[old.asset]
    mix = _VICTIM_MIX[pose_family(old.pose)]
    drawn = list(mix)[int(rng.choice(len(mix), p=np.array(list(mix.values())) / sum(mix.values())))]
    tags = [drawn] + [tag for tag in mix if tag != drawn]
    poses = [variants(tag)[variant % len(variants(tag))] for tag in tags]
    step = _direction_to_step(placer, old) if old.near_step else None
    jitter = float(rng.uniform(-0.35, 0.35))

    best, best_misfit = None, math.inf
    for far in (False, True):
        for pose in poses:
            for c in _places(placer, old, spec, pose, step, jitter, far):
                rest = rest_on_terrain(placer, c)
                if rest is None:
                    continue
                misfit = _misfit(rest, pose)
                if misfit <= 0:
                    return _posed_object(placer, c, rest, old.name, old.group)
                if misfit < best_misfit:
                    best, best_misfit = (c, rest), misfit
    if best is None:
        raise RuntimeError(f"no natural pose fits the place of {old.name}")
    return _posed_object(placer, *best, old.name, old.group)


def _places(
    placer: Placer, old: SceneObject, spec: AssetSpec, pose: str, step, jitter: float, far: bool
) -> Iterator[Candidate]:
    """Allowed places for a pose, best first: within the circle around ``old``, or (``far``) up to 1 m away."""
    hx, hy = _half_size(spec, pose, old.scale)
    radius = math.hypot(hx, hy)
    room = old.radius - radius
    if room < 0 and not far:
        return
    moves = _far_moves(old.yaw) if far else _near_moves(old.yaw, pose, step, room, jitter)
    for yaw, dx, dy in moves:
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        c = Candidate(spec, pose, yaw, old.scale, old.center[0] + dx, old.center[1] + dy)
        if old.in_area and not placer.inside_area(c, hx, hy):
            continue
        if far and not placer.is_free(c.x, c.y, radius, group=old.group, ignore=old):
            continue
        yield c


def _near_moves(old_yaw: float, pose: str, step, room: float, jitter: float) -> Iterator[tuple[float, float, float]]:
    """(yaw, dx, dy): first slid towards the step, then turned and moved by up to 0.3 m."""
    yaws = [old_yaw, old_yaw + math.pi]
    slides = [(0.0, 0.0)]
    if step is not None:
        (ux, uy), distance = step
        slides = [(float(d) * ux, float(d) * uy) for d in np.arange(min(room, distance), 0.0, -0.05)] + slides
        if pose_family(pose) == "sitting":  # lean the back (+Y) against the step
            back = math.atan2(-ux, uy)
            yaws = [back + jitter, back - jitter, back]
    for yaw in yaws:
        for dx, dy in slides:
            yield yaw, dx, dy
    moves = [(r * math.cos(a), r * math.sin(a)) for r in (0.1, 0.2, 0.3) if r <= room for a in _TURNS]
    for dx, dy in [(0.0, 0.0), *moves]:
        for turn in _TURNS:
            yield old_yaw + turn, dx, dy


def _far_moves(old_yaw: float) -> Iterator[tuple[float, float, float]]:
    for r in (0.4, 0.6, 0.8, 1.0):
        for a in _TURNS:
            for turn in _TURNS:
                yield old_yaw + turn, r * math.cos(a), r * math.sin(a)


def place_responders(placer: Placer, n: int, rng: np.random.Generator, tags: tuple[str, ...]) -> None:
    """Add up to ``n`` responders: one by the vehicle, the others around the landing pad.

    Responder ``k`` does what ``tags[k]`` says. Each wears another uniform, not a victim's if possible.
    """
    vehicle = next(iter(placer.of_category("vehicle")), None)
    pad = placer.of_category("landing_pad")[0]
    victims = {o.asset for o in placer.of_category("person")}
    taken: set[str] = set()
    for k in range(n):
        poses = variants(tags[k % len(tags)])
        free = [key for key in RESPONDER_ASSETS if key not in taken]
        uniforms = [key for key in free if key not in victims] or free
        anchors = [vehicle, pad] if k == 0 and vehicle is not None else [pad]
        for anchor in anchors:
            responder = _find_responder(placer, anchor, uniforms, poses, rng)
            if responder is not None:
                placer.objects.append(responder)
                taken.add(responder.asset)
                break


def _find_responder(
    placer: Placer, anchor: SceneObject, uniforms: list[str], poses: tuple[str, ...], rng: np.random.Generator
) -> SceneObject | None:
    """A responder within a few metres of the vehicle, facing it, or of the landing pad, facing the survey area."""
    at_pad = anchor.category == "landing_pad"
    looks_at = placer.site.area.center if at_pad else anchor.center[:2]
    keep_off = placer.cfg.apron_half * 1.2 if at_pad else anchor.radius
    for _ in range(600):
        spec = ASSETS[uniforms[int(rng.integers(len(uniforms)))]]
        pose = poses[int(rng.integers(len(poses)))]
        scale = float(rng.uniform(*spec.scale_range))
        hx, hy = _half_size(spec, pose, scale)
        radius = math.hypot(hx, hy)
        nearest = keep_off + radius + 0.3
        distance, angle = float(rng.uniform(nearest, nearest + 2.2)), float(rng.uniform(-math.pi, math.pi))
        x, y = anchor.center[0] + distance * math.cos(angle), anchor.center[1] + distance * math.sin(angle)
        # The characters face -Y.
        yaw = math.atan2(looks_at[0] - x, -(looks_at[1] - y)) + float(rng.uniform(-0.4, 0.4))
        c = Candidate(spec, pose, yaw, scale, x, y)
        inside = placer.site.in_bounds(x, y, radius + 0.3) if at_pad else placer.inside_area(c, hx, hy)
        if not inside or not placer.is_free(x, y, radius, group=RESPONDER_GROUP):
            continue
        rest = rest_on_terrain(placer, c)
        if rest is None or _misfit(rest, pose) > 0 or abs(rest.ground - anchor.ground_z) > 0.15:
            continue
        return _posed_object(placer, c, rest, None, RESPONDER_GROUP)
    return None


def pose_people(placer: Placer) -> None:
    """Re-pose every person in place and add the responders.

    The random numbers come from streams of their own, so the rest of the site is the T-pose site's.
    """
    cfg = placer.cfg
    rng = np.random.default_rng([int(cfg.seed), 0x5A12, 0x9E0])
    rng_variants = np.random.default_rng([int(cfg.seed), 0x5A12, 0x9E1])
    for i, old in enumerate(placer.objects):
        if old.category == "person":
            placer.objects[i] = repose(placer, old, rng, int(rng_variants.integers(1 << 16)))
    tags = tuple(RESPONDER_TAGS[int(k)] for k in rng_variants.permutation(len(RESPONDER_TAGS)))
    lo, hi = cfg.num_responders
    place_responders(placer, int(rng.integers(int(lo), int(hi) + 1)), rng, tags)
