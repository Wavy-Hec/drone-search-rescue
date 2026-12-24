"""From detection boxes to pins: where a box is in the world, and which boxes show the same object."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .geometry import PinholeCamera
from .mapping import MAX_DEPTH, ElevationMap, intersect_rays_with_map

NADIR_LIMIT_DEG = 35.0  # up to this tilt the camera counts as looking straight down
DEPTH_WINDOW = 0.3  # side of the depth window, as a fraction of the box


class Geolocator:
    """World position of a detection box from the depth inside it, or else from the elevation map.

    ``ref`` is the point of the box that is located: ``"center"``, ``"bottom"`` (where an object stands on the ground
    in an oblique view) or ``"auto"``, which chooses by the tilt of the camera.
    """

    def __init__(
        self, elevation: ElevationMap | None = None, ground_z: float = 0.0, ref: str = "auto", min_range: float = 0.5
    ):
        if ref not in ("auto", "center", "bottom"):
            raise ValueError(f"unknown reference point {ref!r}")
        self.elevation = elevation
        self.ground_z = float(ground_z)
        self.ref = ref
        self.min_range = float(min_range)  # nearer depth is the drone itself [m]

    def reference(self, cam: PinholeCamera) -> str:
        """``"center"`` or ``"bottom"`` for a view of this camera."""
        if self.ref != "auto":
            return self.ref
        return "center" if cam.nadir_angle_deg() <= NADIR_LIMIT_DEG else "bottom"

    def locate(self, box: ArrayLike, cam: PinholeCamera, depth: np.ndarray | None = None) -> dict:
        """Locate a box (x1, y1, x2, y2) [px, continuous].

        Returns ``xyz`` (3,), ``ok`` and ``method``: "depth", "map", "plane" (unknown ground, ``ground_z``) or "none".
        """
        x1, y1, x2, y2 = (float(b) for b in box)
        height = max(y2 - y1, 1.0)
        half_w = max(1.0, DEPTH_WINDOW * max(x2 - x1, 1.0) / 2)
        half_h = max(1.0, DEPTH_WINDOW * height / 2)
        x = 0.5 * (x1 + x2)
        if self.reference(cam) == "center":
            y = 0.5 * (y1 + y2)
            top, bottom = y - half_h, y + half_h
        else:
            y = y2 - 0.05 * height
            top, bottom = y2 - 2 * half_h, y2
        u, v = x - 0.5, y - 0.5  # pixel indices
        if depth is not None:
            d = self._median_depth(depth, x - half_w, x + half_w, top, bottom)
            if d is not None:
                return {"ok": True, "method": "depth", "xyz": cam.backproject([u], [v], [d])[0]}
        P, ok = intersect_rays_with_map(cam.t, cam.rays([u], [v]), self.elevation, self.ground_z)
        if not ok[0]:
            return {"ok": False, "method": "none", "xyz": np.full(3, np.nan)}
        known = self.elevation is not None and np.isfinite(self.elevation.heights_at(P[:, 0], P[:, 1])[0])
        return {"ok": True, "method": "map" if known else "plane", "xyz": P[0]}

    def _median_depth(self, depth: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> float | None:
        rows = slice(max(0, math.floor(y0)), max(0, math.ceil(y1)))
        cols = slice(max(0, math.floor(x0)), max(0, math.ceil(x1)))
        window = np.asarray(depth[rows, cols], dtype=np.float64)
        window = window[(window > self.min_range) & (window < MAX_DEPTH)]
        return float(np.median(window)) if window.size else None


@dataclass(eq=False)
class TrackedObject:
    """One object built from repeated detections. The means are weighted with the confidences."""

    id: int
    cls: str
    pos: np.ndarray  # mean position [m]
    conf_max: float
    conf_sum: float
    hits: int  # detections
    first_seen: float  # [s]
    last_seen: float
    wsum: float  # sum of the weights
    drone_id: int = 0  # the drone that saw it first
    last_box: tuple | None = None  # [px]
    views: int = 0  # camera frames that had it in view, detected or not
    sq_sum: float = 0.0  # weighted sum of the squared horizontal distances from the mean [m^2]

    @property
    def conf(self) -> float:
        """Mean confidence."""
        return self.conf_sum / max(1, self.hits)

    @property
    def spread(self) -> float:
        """Weighted RMS horizontal distance of the detections from the mean [m]."""
        return math.sqrt(self.sq_sum / self.wsum)

    @property
    def detection_rate(self) -> float:
        """Fraction of the frames with the object in view that detected it (1 while no view is counted)."""
        return self.hits / max(self.views, self.hits, 1)

    def add(self, xyz: np.ndarray, conf: float, weight: float, t: float, box: tuple | None) -> None:
        """Take in one more detection."""
        new_pos = (self.pos * self.wsum + xyz * weight) / (self.wsum + weight)
        # exact update of the squared distances while the mean moves (Welford)
        self.sq_sum += weight * float(np.dot(xyz[:2] - self.pos[:2], xyz[:2] - new_pos[:2]))
        self.pos = new_pos
        self.wsum += weight
        self.hits += 1
        self.conf_sum += conf
        self.conf_max = max(self.conf_max, conf)
        self.last_seen = max(self.last_seen, t)
        self.last_box = box

    def absorb(self, other: TrackedObject) -> None:
        """Take in all detections of another object."""
        w = self.wsum + other.wsum
        gap = float(np.sum((self.pos[:2] - other.pos[:2]) ** 2))
        self.sq_sum += other.sq_sum + self.wsum * other.wsum / w * gap
        self.pos = (self.pos * self.wsum + other.pos * other.wsum) / w
        self.wsum = w
        self.hits += other.hits
        self.conf_sum += other.conf_sum
        self.conf_max = max(self.conf_max, other.conf_max)
        self.first_seen = min(self.first_seen, other.first_seen)
        self.last_seen = max(self.last_seen, other.last_seen)
        self.views = max(self.views, other.views)  # both were in view in the same frames

    def to_dict(self) -> dict:
        """The record in ``detections.json``."""
        return {
            "id": self.id,
            "class": self.cls,
            "x": float(self.pos[0]),
            "y": float(self.pos[1]),
            "z": float(self.pos[2]),
            "confidence": round(self.conf, 4),
            "confidence_max": round(self.conf_max, 4),
            "hits": self.hits,
            "first_seen": round(self.first_seen, 3),
            "last_seen": round(self.last_seen, 3),
            "spread_m": round(self.spread, 3),
            "views": self.views,
            "detection_rate": round(self.detection_rate, 3),
            "drone_id": self.drone_id,
        }


def match_nearest(candidates: list[tuple[float, int, int]]) -> list[tuple[float, int, int]]:
    """Greedy one-to-one matching: of the possible pairs ``(distance, i, j)``, the ones to keep, nearest first."""
    used_i, used_j, matches = set(), set(), []
    for distance, i, j in sorted(candidates):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matches.append((distance, i, j))
    return matches


def horizontal_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(*(a[:2] - b[:2])))


class ObjectTracker:
    """Collects the detections of all frames into objects.

    A detection belongs to the nearest object of its class within the merge radius. Two detections of one frame never
    go to the same object, but objects of a class that come within half the merge radius of each other are merged.
    An object is confirmed after ``min_hits`` detections. With ``min_rate`` above 0 it must also have been detected in
    that fraction of the frames that had it in view.
    """

    def __init__(
        self, merge_radius: float = 2.0, min_hits: int = 2, class_radius: dict | None = None, min_rate: float = 0.0
    ):
        self.merge_radius = float(merge_radius)
        self.min_hits = int(min_hits)
        self.min_rate = float(min_rate)
        self.class_radius = dict(class_radius or {})
        self.objects: list[TrackedObject] = []
        self.n_detections = 0
        self._next_id = 1

    def radius(self, cls: str) -> float:
        """Merge radius of a class [m]."""
        return float(self.class_radius.get(cls, self.merge_radius))

    def update(self, detections: list[dict]) -> list[TrackedObject]:
        """Add the detections of one frame: dicts with ``cls``, ``xyz``, ``conf`` and optionally ``t``, ``box`` and
        ``drone_id``. Returns the object each one went to."""
        dets = [{**d, "xyz": np.asarray(d["xyz"], dtype=np.float64)} for d in detections]
        dets = [d for d in dets if np.isfinite(d["xyz"]).all()]
        self.n_detections += len(dets)
        candidates = []
        for i, d in enumerate(dets):
            for j, ob in enumerate(self.objects):
                if ob.cls == d["cls"]:
                    distance = horizontal_distance(ob.pos, d["xyz"])
                    if distance <= self.radius(ob.cls):
                        candidates.append((distance, i, j))
        assigned = {i: self.objects[j] for _, i, j in match_nearest(candidates)}
        touched = []
        for i, d in enumerate(dets):
            conf = float(d["conf"])
            weight = max(conf, 1e-3)
            t = float(d.get("t", 0.0))
            ob = assigned.get(i)
            if ob is not None:
                ob.add(d["xyz"], conf, weight, t, d.get("box"))
            else:
                ob = TrackedObject(
                    id=self._next_id,
                    cls=d["cls"],
                    pos=d["xyz"],
                    conf_max=conf,
                    conf_sum=conf,
                    hits=1,
                    first_seen=t,
                    last_seen=t,
                    wsum=weight,
                    drone_id=d.get("drone_id", 0),
                    last_box=d.get("box"),
                )
                self._next_id += 1
                self.objects.append(ob)
            touched.append(ob)
        return self._merge_close(touched)

    def _merge_close(self, touched: list[TrackedObject]) -> list[TrackedObject]:
        """Merge until no two objects of a class are too close. Returns ``touched`` with the merged objects replaced."""
        while (pair := self._close_pair()) is not None:
            kept, gone = pair
            kept.absorb(gone)
            self.objects.remove(gone)
            touched = [kept if ob is gone else ob for ob in touched]
        return touched

    def _close_pair(self) -> tuple[TrackedObject, TrackedObject] | None:
        for k, a in enumerate(self.objects):
            for b in self.objects[k + 1 :]:
                if a.cls == b.cls and horizontal_distance(a.pos, b.pos) <= 0.5 * self.radius(a.cls):
                    return a, b
        return None

    def count_views(self, ids: Iterable[int]) -> None:
        """Count one camera frame that had these objects in view. Call it once per frame, after :meth:`update`.

        Two boxes of one frame on the same object are two hits in one view, so the views are kept at least at the hits.
        """
        ids = set(ids)
        for ob in self.objects:
            if ob.id in ids:
                ob.views = max(ob.views + 1, ob.hits)

    def is_confirmed(self, ob: TrackedObject) -> bool:
        return ob.hits >= self.min_hits and (self.min_rate <= 0 or ob.detection_rate >= self.min_rate)

    def confirmed(self) -> list[TrackedObject]:
        return [ob for ob in self.objects if self.is_confirmed(ob)]
