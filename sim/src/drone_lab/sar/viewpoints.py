"""Camera positions for looking at a site: drone frames above chosen objects and close-ups of the people."""

from __future__ import annotations

import math

import numpy as np

from ..paths import Area, lawnmower
from .people import POSES, pose_geometry
from .placement import SceneObject, pose_family
from .scenario import Scenario, TerrainSite
from .topdown import person_tag


def survey_path(scenario: Scenario) -> np.ndarray:
    return lawnmower(Area(*scenario.area), scenario.cfg.survey_spacing, scenario.flight_z)


def drone_targets(scenario: Scenario) -> list[tuple[str, SceneObject, float, float, float]]:
    """Where to hold the drone: ``(tag, object to look at, x, y, yaw)``."""
    pad = next(o for o in scenario.objects if o.category == "landing_pad")
    x, y, _ = survey_path(scenario)[0]
    views = [
        ("landing_pad", pad, pad.center[0], pad.center[1], 0.0),
        ("survey_start", pad, float(x), float(y), 0.0),
        ("landing_pad_yaw90", pad, pad.center[0], pad.center[1], 0.5 * math.pi),
    ]
    people = [o for o in scenario.objects if o.category == "person"]
    if scenario.cfg.people_style == "tpose":
        lying = [o for o in people if o.pose.startswith("lying")]
        wanted = [
            ("person_lying", [o for o in lying if o.near_block]),
            ("person_lying_2", lying),
            ("person_standing", [o for o in people if o.pose == "standing"]),
        ]
    else:  # one person per pose, next to a collapsed building if there is one
        people.sort(key=lambda o: not o.near_block)
        wanted = [
            (f"person_{tag.replace(' ', '_')}", [o for o in people if person_tag(o) == tag])
            for tag in ("lying", "on side", "sitting", "waving", "responder")
        ]
    wanted += [
        ("vehicle", [o for o in scenario.objects if o.category == "vehicle"]),
        ("crates", [o for o in scenario.objects if o.category == "crate" and o.group is not None]),
        ("barrels", [o for o in scenario.objects if o.category == "barrel"]),
        ("tree_inside", [o for o in scenario.objects if o.category == "tree" and o.in_area]),
    ]
    taken = set()
    for tag, candidates in wanted:
        obj = next((o for o in candidates if o.name not in taken), None)
        if obj is not None:
            taken.add(obj.name)
            views.append((tag, obj, obj.center[0], obj.center[1], 0.0))
    return views


def closeups(scenario: Scenario, site: TerrainSite, names: list[str] | None = None):
    """``(tag, person, eye, look-at point)`` for one person per pose, or for the people in ``names``."""
    picks, seen = [], set()
    for o in scenario.objects:
        if o.category != "person":
            continue
        tag = person_tag(o)
        wanted = tag not in seen if names is None else o.name in names
        view = closeup_view(o, site, scenario.objects) if wanted else None
        if view is not None:
            seen.add(tag)
            picks.append((tag.replace(" ", "_"), o, *view))
    return picks


def closeup_view(
    person: SceneObject, site: TerrainSite, objects: list[SceneObject]
) -> tuple[list[float], list[float]] | None:
    """Eye and look-at point of a low view from about 3 m away, None if the terrain or an object is always in the way.

    The camera looks at the face, or as close to it as the line of sight allows, and rather not out over the edge of
    the site.
    """
    family = pose_family(person.pose)
    lying = family == "lying"
    height = person.aabb_max[2] - person.aabb_min[2]
    target = np.array([person.center[0], person.center[1], person.ground_z + (0.5 if lying else 0.55) * height])
    distance = {"lying": 2.8, "sitting": 2.8, "standing": 3.8}[family]
    feet = person.yaw - 0.5 * math.pi  # standing people face this way, lying people have their feet there
    facing = person.yaw if lying else feet
    if person.pose in POSES:
        fx, fy, _ = pose_geometry(person.asset, person.pose).face
        c, s = math.cos(person.yaw), math.sin(person.yaw)
        if math.hypot(fx, fy) > 0.2:
            facing = math.atan2(s * fx + c * fy, c * fx - s * fy)
        best = 0.0 if lying else math.pi / 6.0  # upright people from a little aside
        offsets = sorted(np.linspace(-math.pi, math.pi, 12, endpoint=False), key=lambda d: abs(abs(d) - best))
    else:
        offsets = [0.6, -0.6, 0.0, 1.2, -1.2, math.pi + 0.6, math.pi - 0.6, 1.8, -1.8, math.pi]

    def from_feet(angle: float) -> bool:
        return lying and abs(math.remainder(angle - feet, 2.0 * math.pi)) < math.radians(35.0)

    def rank(offset: float) -> tuple[bool, bool, bool]:
        angle = facing + offset
        behind = target[0] - 12.0 * math.cos(angle), target[1] - 12.0 * math.sin(angle)
        return from_feet(angle), abs(offset) > 1.75, not site.in_bounds(*behind)

    obstacles = [o for o in objects if o is not person and o.category != "landing_pad"]
    for offset in sorted(offsets, key=rank):
        angle = facing + offset
        # from the feet the camera has to be higher, or the chest hides the head
        rise = 1.5 if from_feet(angle) else 0.9
        eye = target + np.array([distance * math.cos(angle), distance * math.sin(angle), rise])
        line = target[None] + np.linspace(0.12, 1.0, 40)[:, None] * (eye - target)[None]
        if np.any(site.heights(line[:, :2]) > line[:, 2] - 0.15):
            continue
        if not any(_segment_hits_box(target, eye, o) for o in obstacles):
            return [float(v) for v in eye], [float(v) for v in target]
    return None


def _segment_hits_box(p0: np.ndarray, p1: np.ndarray, obj: SceneObject, pad: float = 0.05) -> bool:
    """Whether the segment comes within ``pad`` of the object's box (slab test)."""
    lo, hi = np.asarray(obj.aabb_min) - pad, np.asarray(obj.aabb_max) + pad
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if p0[i] < lo[i] or p0[i] > hi[i]:
                return False
            continue
        a, b = (lo[i] - p0[i]) / d[i], (hi[i] - p0[i]) / d[i]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return False
    return True
