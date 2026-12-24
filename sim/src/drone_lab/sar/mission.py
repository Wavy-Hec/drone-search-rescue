"""The search flight: waypoints and phases, camera coverage, ground truth for the ground station, clearance."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from ..paths import Area, cumulative_length, lawnmower

if TYPE_CHECKING:
    from .scenario import SceneObject

PHASES = ("takeoff", "transit", "survey", "return", "descent", "touchdown")
FLIGHT_PHASES = ("transit", "survey", "return")  # away from the pad

HOVER_HEIGHT = 0.5  # start and landing hover above the pad [m]
TOUCHDOWN_HEIGHT = 0.05  # last waypoint above the pad [m]; the drone touches the pad before it gets there

# Gymnasium task for each --pilot of scripts/sar_mission.py. Both policies chase the carrot, a point that moves along
# the path: Isaac Lab's built-in hover policy, or one trained on DroneLab-TrackTrajectory-ARL-Robot-1-v0.
PILOT_TASKS = {
    "hover": "DroneLab-SAR-ARL-Robot-1-v0",
    "trajectory": "DroneLab-SAR-Trajectory-ARL-Robot-1-v0",
}


@dataclass(frozen=True)
class MissionPlan:
    """The path of the whole mission. ``s`` is the distance the carrot has travelled along it [m]."""

    waypoints: np.ndarray  # (N, 3) in the world [m]
    phase_ends: tuple[float, ...]  # s at the end of each phase of PHASES
    speeds: tuple[float, ...]  # carrot speed in each phase [m/s]
    home: tuple[float, float, float]  # centre of the landing pad's top [m]
    area: tuple[float, float, float, float]  # x_min, x_max, y_min, y_max [m]
    flight_z: float  # height of the survey in the world [m]
    spacing: float  # distance between the survey lines [m]
    survey_waypoints: tuple[int, int]  # first and last waypoint of the survey

    @property
    def length(self) -> float:
        return float(self.phase_ends[-1])

    def phase_index(self, s: float) -> int:
        return min(int(np.searchsorted(self.phase_ends, s, side="right")), len(PHASES) - 1)

    def phase(self, s: float) -> str:
        return PHASES[self.phase_index(s)]

    def speed(self, s: float) -> float:
        return self.speeds[self.phase_index(s)]

    def waypoint_index(self, s: float) -> int:
        """Index of the waypoint the carrot is heading for."""
        cum = cumulative_length(self.waypoints)
        return min(int(np.searchsorted(cum, s + 1e-6, side="left")), len(self.waypoints) - 1)

    def to_dict(self) -> dict[str, Any]:
        starts = (0.0, *self.phase_ends[:-1])
        return {
            "home": [round(v, 3) for v in self.home],
            "area": list(self.area),
            "flight_z": round(self.flight_z, 3),
            "spacing": self.spacing,
            "length_m": round(self.length, 2),
            "waypoints": len(self.waypoints),
            "survey_waypoints": list(self.survey_waypoints),
            "phases": {
                name: {"start_m": round(a, 2), "end_m": round(b, 2), "speed_mps": v}
                for name, a, b, v in zip(PHASES, starts, self.phase_ends, self.speeds, strict=True)
            },
        }


def plan_mission(
    area: tuple[float, float, float, float],
    home: tuple[float, float, float],
    flight_z: float,
    spacing: float = 5.0,
    *,
    speed: float = 1.5,
    climb_speed: float = 1.0,
    descent_speed: float = 0.8,
    touchdown_speed: float = 0.3,
) -> MissionPlan:
    """Climb from the pad, fly a lawnmower over ``area`` at ``flight_z``, come back and land."""
    hx, hy, hz = (float(v) for v in home)
    if flight_z <= hz + HOVER_HEIGHT:
        raise ValueError(f"flight_z {flight_z} must be above the hover point {hz + HOVER_HEIGHT}")
    survey = lawnmower(Area(*area), spacing, flight_z)
    hover = np.array([hx, hy, hz + HOVER_HEIGHT])
    top = np.array([hx, hy, float(flight_z)])
    touchdown = np.array([hx, hy, hz + TOUCHDOWN_HEIGHT])
    waypoints = np.vstack([hover, top, survey, top, hover, touchdown])
    cum = cumulative_length(waypoints)
    first, last = 2, 1 + len(survey)
    speeds = (climb_speed, speed, speed, speed, descent_speed, touchdown_speed)
    return MissionPlan(
        waypoints=waypoints,
        phase_ends=tuple(float(cum[i]) for i in (1, first, last, last + 1, last + 2, last + 3)),
        speeds=tuple(float(v) for v in speeds),
        home=(hx, hy, hz),
        area=tuple(float(v) for v in area),
        flight_z=float(flight_z),
        spacing=float(spacing),
        survey_waypoints=(first, last),
    )


def set_terrain_seed(env_cfg: Any, seed: int) -> None:
    """Build the terrain from ``seed`` and hand the same generator to the site, so the objects stand on it."""
    generator = env_cfg.scene.terrain.terrain_generator
    generator.seed = int(seed)
    env_cfg.scene.sar_site.spawn.terrain_generator = generator


def survey_geometry(
    flight_z: float,
    spacing: float,
    speed: float,
    focal_px: float,
    image_size: tuple[int, int],
    min_clearance: float,
) -> dict[str, float]:
    """Footprint, resolution and overlaps of the camera over flat ground at z = 0, at 10 frames per second.

    ``min_clearance`` is the camera's height above the highest terrain [m]. The strip it sees there (``min_swath_m``)
    must stay wider than ``spacing``, or the photo map gets gaps. The image width lies across the survey lines.
    """
    w, h = image_size
    height = flight_z - 0.1  # the camera hangs 0.1 m below the body
    gsd = height / focal_px
    across, along = w * gsd, h * gsd
    step = speed / 10.0
    return {
        "camera_height_m": height,
        "gsd_cm_per_px": 100.0 * gsd,
        "footprint_across_m": across,
        "footprint_along_m": along,
        "side_overlap_m": across - spacing,
        "side_overlap_pct": 100.0 * (across - spacing) / across,
        "frame_spacing_m": step,
        "forward_overlap_pct": 100.0 * (1.0 - step / along),
        "seconds_in_view": along / max(speed, 1e-9),
        "min_swath_m": w * min_clearance / focal_px,
    }


def gt_objects(objects: Iterable[SceneObject]) -> list[dict[str, Any]]:
    """The labelled objects in the format of the ground station's ``GT_OBJECTS`` message.

    ``pos`` is the centre on the ground and ``top_z`` the top of the object's box. Trees have no label and are left out.
    """
    return [
        {
            "id": o.name,
            "class": o.category,
            "pos": [round(float(o.center[0]), 3), round(float(o.center[1]), 3), round(float(o.ground_z), 3)],
            "size": [round(2.0 * float(v), 3) for v in o.half_extents],
            "yaw": round(float(o.yaw), 4),
            "pose": o.pose,
            "top_z": round(float(o.aabb_max[2]), 3),
        }
        for o in objects
        if o.labeled
    ]


class ClearanceMonitor:
    """Closest approach of the drone to the terrain (the scanner's ray hits) and to the objects (their boxes).

    Take-off and landing do not count, they come close to the pad on purpose.
    """

    def __init__(self, objects: Iterable[SceneObject]):
        obstacles = [o for o in objects if o.category != "landing_pad"]
        self.names = [o.name for o in obstacles]
        self.lo = np.array([o.aabb_min for o in obstacles], dtype=np.float64).reshape(-1, 3)
        self.hi = np.array([o.aabb_max for o in obstacles], dtype=np.float64).reshape(-1, 3)
        self.terrain: dict[str, Any] = {"distance_m": np.inf}
        self.object: dict[str, Any] = {"distance_m": np.inf}

    def update(self, t: float, pos: ArrayLike, phase: str, hits: ArrayLike | None = None) -> None:
        """Record the drone at ``pos`` (3,) with the ray hits (N, 3) of the same step, inf where a ray missed."""
        if phase not in FLIGHT_PHASES:
            return
        p = np.array(pos, dtype=np.float64)
        if hits is not None:
            h = np.asarray(hits, dtype=np.float64)
            h = h[np.isfinite(h).all(axis=1)]
            if len(h):
                d = float(np.linalg.norm(h - p, axis=1).min())
                if d < self.terrain["distance_m"]:
                    self.terrain = {"distance_m": d, "t": float(t), "drone": p}
        if not self.names:
            return
        gaps = np.linalg.norm(np.maximum(np.maximum(self.lo - p, 0.0), p - self.hi), axis=1)
        i = int(np.argmin(gaps))
        if gaps[i] < self.object["distance_m"]:
            self.object = {"distance_m": float(gaps[i]), "t": float(t), "drone": p, "name": self.names[i]}

    def summary(self) -> dict[str, Any]:
        """Closest approaches for ``mission.json``; a distance is None where nothing was measured."""
        terrain, obj = _rounded(self.terrain), _rounded(self.object)
        measured = [d["distance_m"] for d in (terrain, obj) if d["distance_m"] is not None]
        return {
            "closest_m": min(measured, default=None),
            "terrain": terrain,
            "objects": obj,
            "phases": list(FLIGHT_PHASES),
        }


def _rounded(approach: dict[str, Any]) -> dict[str, Any]:
    if "t" not in approach:
        return {"distance_m": None}
    return approach | {
        "distance_m": round(approach["distance_m"], 3),
        "t": round(approach["t"], 3),
        "drone": [round(float(v), 3) for v in approach["drone"]],
    }
