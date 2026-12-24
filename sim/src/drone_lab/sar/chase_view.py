"""What the Isaac Sim window and the videos show beyond the site: follow camera, scan dots, ground to the horizon.

The extras are in an RTX scene partition of their own that only the window's camera renders. The drone's camera, and so
the detector and the photo map, never sees them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pxr import Usd

CHASE_PARTITION = "chase_view"
DRONE_CAMERA_PARTITION = "drone_camera"  # holds nothing: its cameras render only what is in no partition, the site
CHASE_ROOT = "/World/chase_view"
SKIRT_EXTENT = 2000.0  # [m]
SCAN_DOT_RADIUS = 0.04  # [m]
SCAN_DOT_COLOR = (0.15, 0.95, 1.0)


@dataclass
class FollowCamera:
    """Third-person camera that follows the drone smoothly and keeps the ground under it in the picture."""

    offset: tuple[float, float, float] = (-4.5, -6.5, 6.0)  # eye relative to the look-at point [m]
    look_below: float = 0.3  # look-at point between the drone (0) and the ground under it (1)
    focal_length: float = 15.0  # [mm], a field of view of 70 deg
    bounds: tuple[float, float, float, float] | None = None  # x_min, x_max, y_min, y_max that the eye stays in [m]
    # While the drone crosses from the first to the second x, the eye swings to the mirrored offset. At both ends of
    # the survey lines the camera then looks back over the site and not out over its edge.
    swing_x: tuple[float, float] | None = None
    tau_xy: float = 0.4  # time constants of the smoothing [s]
    tau_z: float = 0.5
    _target: np.ndarray | None = field(default=None, init=False, repr=False)

    def eye_offset(self, x: float) -> np.ndarray:
        """Eye relative to the look-at point when that point is at ``x``."""
        off = np.asarray(self.offset, dtype=np.float64)
        if self.swing_x is None:
            return off
        x0, x1 = self.swing_x
        s = min(max((x - x0) / max(x1 - x0, 1e-9), 0.0), 1.0)
        s = s * s * (3.0 - 2.0 * s)  # smoothstep: the turn starts and ends without a jerk
        a0, a1 = math.atan2(off[1], off[0]), math.atan2(off[1], -off[0])
        a, r = a0 + s * (a1 - a0), math.hypot(off[0], off[1])
        return np.array([r * math.cos(a), r * math.sin(a), off[2]])

    def update(self, drone_pos, ground_z: float | None, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Move on by ``dt`` seconds and return the eye and the look-at point. ``ground_z`` None: look at the drone."""
        goal = np.array(drone_pos, dtype=np.float64)
        if ground_z is not None:
            goal[2] -= self.look_below * max(goal[2] - ground_z, 0.0)
        if self._target is None:
            self._target = goal
        else:
            a_xy = 1.0 - math.exp(-dt / self.tau_xy)
            a_z = 1.0 - math.exp(-dt / self.tau_z)
            self._target[:2] += a_xy * (goal[:2] - self._target[:2])
            self._target[2] += a_z * (goal[2] - self._target[2])
        target = self._target.copy()
        eye = target + self.eye_offset(target[0])
        if self.bounds is not None:
            x0, x1, y0, y1 = self.bounds
            eye[0] = min(max(eye[0], x0), x1)
            eye[1] = min(max(eye[1], y0), y1)
        return eye, target


def ground_below(hits_w: np.ndarray) -> float | None:
    """Median height of the scan hits (N, 3), or None if every ray missed."""
    hits = np.asarray(hits_w, dtype=np.float64)
    z = hits[np.all(np.isfinite(hits), axis=1), 2]
    return float(np.median(z)) if z.size else None


def set_focal_length(stage: Usd.Stage, camera_path: str, focal_length: float) -> None:
    from pxr import Usd, UsdGeom

    with Usd.EditContext(stage, stage.GetSessionLayer()):  # where Kit keeps its own viewport camera
        UsdGeom.Camera(stage.GetPrimAtPath(camera_path)).GetFocalLengthAttr().Set(float(focal_length))


def isolate_chase_view(stage: Usd.Stage, viewer_camera_path: str, drone_camera_paths: list[str]) -> None:
    """Let the viewer camera see the extras and the drone's cameras not. Call it before anything is added."""
    from pxr import Sdf, Usd

    tokens = {viewer_camera_path: CHASE_PARTITION} | dict.fromkeys(drone_camera_paths, DRONE_CAMERA_PARTITION)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path, token in tokens.items():
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"no camera prim at {path}")
            attr = prim.GetAttribute("omni:scenePartition") or prim.CreateAttribute(
                "omni:scenePartition", Sdf.ValueTypeNames.Token
            )
            attr.Set(token)


def _define_chase_root(stage: Usd.Stage) -> None:
    from pxr import Sdf, UsdGeom

    if stage.GetPrimAtPath(CHASE_ROOT).IsValid():
        return
    root = UsdGeom.Xform.Define(stage, CHASE_ROOT).GetPrim()
    UsdGeom.PrimvarsAPI(root).CreatePrimvar("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(CHASE_PARTITION)


def rim_points(bounds: tuple[float, float, float, float], inset: float = 0.1, n: int = 50) -> np.ndarray:
    """Points (4 n, 2) along the edge of the site, ``inset`` metres inside it."""
    x0, x1, y0, y1 = bounds
    s = np.linspace(0.0, 1.0, n)
    xs = x0 + inset + (x1 - x0 - 2.0 * inset) * s
    ys = y0 + inset + (y1 - y0 - 2.0 * inset) * s
    south, north = np.full(n, y0 + inset), np.full(n, y1 - inset)
    west, east = np.full(n, x0 + inset), np.full(n, x1 - inset)
    return np.concatenate([np.column_stack(side) for side in ((xs, south), (xs, north), (west, ys), (east, ys))])


def skirt_mesh(
    bounds: tuple[float, float, float, float], extent: float, z: float
) -> tuple[np.ndarray, list[int], list[int]]:
    """Flat frame around the site, ``extent`` metres wide: points (8, 3), face vertex counts and indices.

    The site itself stays open, so the frame cannot cover pits that lie below ``z``.
    """
    x0, x1, y0, y1 = bounds
    inner = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    outer = [
        (x0 - extent, y0 - extent),
        (x1 + extent, y0 - extent),
        (x1 + extent, y1 + extent),
        (x0 - extent, y1 + extent),
    ]
    points = np.array([(x, y, z) for x, y in outer + inner], dtype=np.float64)
    indices: list[int] = []
    for i in range(4):
        j = (i + 1) % 4
        indices += [i, j, 4 + j, 4 + i]  # counter-clockwise seen from above
    return points, [4] * 4, indices


def spawn_ground_skirt(
    stage: Usd.Stage, bounds: tuple[float, float, float, float], z: float, material_path: str
) -> None:
    """Ground from the site's edge to the horizon, at height ``z``, for the viewer camera only.

    The material is projected in world space, so the site's own grass goes on without a seam. A site without ground
    materials gets a plain green-brown.
    """
    from pxr import Gf, UsdGeom, UsdShade, Vt

    _define_chase_root(stage)
    points, counts, indices = skirt_mesh(bounds, SKIRT_EXTENT, z)
    mesh = UsdGeom.Mesh.Define(stage, f"{CHASE_ROOT}/ground_skirt")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * len(indices))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    material = stage.GetPrimAtPath(material_path)
    if material.IsValid():
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(material))
    else:
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.36, 0.18)])


class ScanRays:
    """The hits of the mapping scanner as glowing dots on the ground, for the viewer camera only."""

    def __init__(self, stage: Usd.Stage, num_rays: int):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        _define_chase_root(stage)
        material = sim_utils.PreviewSurfaceCfg(diffuse_color=SCAN_DOT_COLOR, emissive_color=SCAN_DOT_COLOR)
        self._markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path=f"{CHASE_ROOT}/scan_rays",
                markers={"hit": sim_utils.SphereCfg(radius=SCAN_DOT_RADIUS, visual_material=material)},
            )
        )
        self._stage = stage
        self._num_rays = num_rays
        self._partitioned = False

    def update(self, hits_w: np.ndarray) -> None:
        """Show the hits (N, 3). A ray that missed (inf) keeps its dot at size 0: the partition is set per dot."""
        hits = np.asarray(hits_w, dtype=np.float64)
        ok = np.all(np.isfinite(hits), axis=1)
        self._markers.visualize(
            translations=np.where(ok[:, None], hits, 0.0).astype(np.float32),
            scales=np.repeat(ok[:, None], 3, axis=1).astype(np.float32),
        )
        if not self._partitioned:
            self._assign_partition()

    def _assign_partition(self) -> None:
        from pxr import Sdf, UsdGeom, Vt

        prim = self._stage.GetPrimAtPath(self._markers.prim_path)
        if not prim.IsValid():
            return
        # RTX reads the partition of a point instancer per instance, not from the parent prim
        primvar = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "omni:scenePartition", Sdf.ValueTypeNames.TokenArray, UsdGeom.Tokens.vertex
        )
        primvar.Set(Vt.TokenArray([CHASE_PARTITION] * self._num_rays))
        self._partitioned = True
