# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""What the camera of the depth task sees, without a simulator: how much of the robot itself and which ground.

The robot stands in its default pose on flat ground, and every pixel's ray is cut with its meshes and with the ground.

    PYTHONPATH=src python scripts/depth_camera_study.py --markdown --mount front60:0.47,0,0.08:60
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from isaaclab.sensors import CameraCfg

# position and rotation (x, y, z, w) of the first camera, on a mast above the trunk, for comparison
MOUNT_2X = ((-0.25, 0.0, 0.7), (0.24184, -0.24184, -0.66446, 0.66446))
GEOMETRY_KINDS = ("visuals", "collisions")
HEADER = (
    "| mount | pos (trunk frame) | geometry | robot % | nearest ground x, centre / feet [m] "
    "| farthest ground x [m] | ground ray length [m] | > far clip % | > 1.0 m % |"
)


def quat_to_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = quat_xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pitch_down_quat(pitch_deg: float) -> tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) of a camera that looks forward and ``pitch_deg`` down (OpenGL: it looks along -z)."""
    t = math.radians(pitch_deg) / 2
    c, s = math.cos(t), math.sin(t)
    return ((c - s) / 2, (s - c) / 2, -(c + s) / 2, (c + s) / 2)


def posed_robot_triangles(
    usd_path: str | Path, joint_pos: dict[str, float]
) -> tuple[dict[tuple[str, str], np.ndarray], float]:
    """Triangles (N, 3, 3) of every ``(link, kind)`` in the trunk's frame, and the trunk's height when standing."""
    from pxr import Usd, UsdGeom  # here, because the camera geometry above and below works without USD

    from robot_usd import Robot

    robot = Robot(Path(usd_path))
    poses = robot.link_poses(joint_pos)
    triangles = {}
    for name, link in robot.links.items():
        for kind in GEOMETRY_KINDS:
            parts = []
            for prim in Usd.PrimRange(link.GetChild(kind), Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh):
                    mesh, pose = UsdGeom.Mesh(prim), poses[name] @ robot.pose_in_link(prim, name)
                    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ pose[:3, :3].T + pose[:3, 3]
                    # all faces of this robot's meshes are triangles
                    parts.append(points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)])
            triangles[name, kind] = np.concatenate(parts).astype(np.float32)
    lowest = min(float(t[..., 2].min()) for (_, kind), t in triangles.items() if kind == "collisions")
    return triangles, -lowest


def camera_rays(
    pos: Sequence[float],
    rot_xyzw: Sequence[float],
    width: int,
    height: int,
    focal_length: float,
    horizontal_aperture: float,
    vertical_aperture: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Origin and unit directions of a pinhole camera's pixels, row by row. ``None`` stands for square pixels."""
    vertical_aperture = vertical_aperture or horizontal_aperture * height / width
    fx, fy = width * focal_length / horizontal_aperture, height * focal_length / vertical_aperture
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    dirs = np.stack([(u - width / 2) / fx, -(v - height / 2) / fy, -np.ones_like(u)], -1).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return np.asarray(pos, dtype=float), dirs @ quat_to_matrix(rot_xyzw).T


def _hits_box(origin: np.ndarray, dirs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Which rays hit the axis-aligned box from ``lo`` to ``hi`` (slab test)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - origin) / dirs, (hi - origin) / dirs
    t_near = np.nanmax(np.minimum(t1, t2), axis=1)
    t_far = np.nanmin(np.maximum(t1, t2), axis=1)
    return t_far >= np.maximum(t_near, 0.0)


def _ray_triangles(origin: np.ndarray, dirs: np.ndarray, tris: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Distance to the nearest triangle on each ray, inf for a miss (Moller-Trumbore)."""
    best = np.full(len(dirs), np.inf)
    d = dirs.astype(np.float32)
    o = origin.astype(np.float32)
    for s in range(0, len(tris), chunk):
        v0 = tris[s : s + chunk, 0]
        e1, e2 = tris[s : s + chunk, 1] - v0, tris[s : s + chunk, 2] - v0
        p = np.cross(d[:, None, :], e2[None])
        det = np.einsum("rtk,tk->rt", p, e1)
        valid = np.abs(det) > 1e-12
        inv = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = o - v0
        bary_u = np.einsum("rtk,tk->rt", p, tvec) * inv
        q = np.cross(tvec, e1)
        bary_v = (d @ q.T) * inv
        dist = (q * e2).sum(1)[None] * inv
        hit = valid & (bary_u >= 0) & (bary_v >= 0) & (bary_u + bary_v <= 1) & (dist > 1e-6)
        best = np.minimum(best, np.where(hit, dist, np.inf).min(1))
    return best


def study_mount(
    origin: np.ndarray, dirs: np.ndarray, triangles: dict, kind: str, standing_height: float, far_clip: float
) -> dict:
    """Share of the pixels that see the robot, and which part of the ground the others see, for one kind of mesh."""
    t_robot = np.full(len(dirs), np.inf)
    for (_, k), tris in triangles.items():
        if k != kind:
            continue
        points = tris.reshape(-1, 3)
        near = _hits_box(origin, dirs, points.min(0) - 1e-4, points.max(0) + 1e-4)  # saves most of the time
        if near.any():
            t_robot[near] = np.minimum(t_robot[near], _ray_triangles(origin, dirs[near], tris))
    with np.errstate(divide="ignore"):
        t_ground = np.where(dirs[:, 2] < 0, (-standing_height - origin[2]) / dirs[:, 2], np.inf)
    robot_first = t_robot < np.minimum(t_ground, far_clip)
    ground_first = ~robot_first & (t_ground <= far_clip)
    hits = origin + dirs * t_ground[:, None]
    x, y = hits[ground_first, 0], np.abs(hits[ground_first, 1])

    def nearest(lo: float, hi: float) -> float:
        strip = (y >= lo) & (y < hi)
        return float(x[strip].min()) if strip.any() else math.nan

    return {
        "robot_pct": 100.0 * robot_first.mean(),
        "nearest_ground_centre": nearest(0.0, 0.1),
        "nearest_ground_feet": nearest(0.1, 0.3),
        "farthest_ground": float(x.max()) if len(x) else math.nan,
        "ground_ray_min": float(t_ground.min()),
        "ground_ray_max": float(t_ground[np.isfinite(t_ground)].max()) if np.isfinite(t_ground).any() else math.inf,
        "beyond_far_clip_pct": 100.0 * (t_ground > far_clip).mean(),
        "beyond_1m_pct": 100.0 * (t_ground > 1.0).mean(),
    }


def configured_setup() -> tuple[CameraCfg, str, dict[str, float]]:
    """Camera settings, robot file and default joint positions of the depth task."""
    from quadruped_lab.tasks.locomotion.config.custom_quad.rough_env_depth_cfg import CustomQuadRoughDepthEnvCfg

    scene = CustomQuadRoughDepthEnvCfg().scene
    robot = scene.robot.default  # the one for PhysX
    return scene.depth_camera, robot.spawn.usd_path, dict(robot.init_state.joint_pos)


def main() -> int:
    """Print a row per mount and kind of mesh. Returns 1 if the configured camera sees more than ``--max-robot-pct``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mount", action="append", default=[], help="one more mount, NAME:X,Y,Z:PITCH_DEG")
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table")
    parser.add_argument("--max-robot-pct", type=float, default=None, help="fail if the configured camera sees more")
    args = parser.parse_args()

    cam, usd_path, joint_pos = configured_setup()
    spawn, far_clip = cam.spawn, cam.spawn.clipping_range[1]
    triangles, standing_height = posed_robot_triangles(usd_path, joint_pos)
    mounts = [("configured", cam.offset.pos, cam.offset.rot), ("2.x patch", *MOUNT_2X)]
    for spec in args.mount:
        name, pos, pitch = spec.split(":")
        mounts.append((name, tuple(float(v) for v in pos.split(",")), pitch_down_quat(float(pitch))))

    print(
        f"camera {cam.width}x{cam.height}, focal {spawn.focal_length} mm, aperture {spawn.horizontal_aperture} mm, "
        f"far clip {far_clip} m; robot posed at its default joint positions, trunk origin {standing_height:.3f} m"
        " above flat ground"
    )
    if args.markdown:
        print(HEADER)
        print("|" + "---|" * HEADER.count(" |"))
    worst = 0.0
    for name, pos, rot in mounts:
        origin, dirs = camera_rays(
            pos, rot, cam.width, cam.height, spawn.focal_length, spawn.horizontal_aperture, spawn.vertical_aperture
        )
        for kind in GEOMETRY_KINDS:
            r = study_mount(origin, dirs, triangles, kind, standing_height, far_clip)
            if name == "configured":
                worst = max(worst, r["robot_pct"])
            cells = [
                name,
                str(pos),
                kind,
                f"{r['robot_pct']:.1f}",
                f"{r['nearest_ground_centre']:.2f} / {r['nearest_ground_feet']:.2f}",
                f"{r['farthest_ground']:.2f}",
                f"{r['ground_ray_min']:.2f}-{r['ground_ray_max']:.2f}",
                f"{r['beyond_far_clip_pct']:.1f}",
                f"{r['beyond_1m_pct']:.1f}",
            ]
            print("| " + " | ".join(cells) + " |" if args.markdown else "  ".join(cells))
    if args.max_robot_pct is not None and worst > args.max_robot_pct:
        print(f"the configured camera sees the robot in {worst:.1f} % of the pixels", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
