"""The drone's downward RGB-D camera: intrinsics, mount, coverage on the ground and projections (numpy only)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

HORIZONTAL_APERTURE = 20.955  # Isaac Lab's default; only its ratio to the focal length matters


@dataclass(frozen=True)
class CameraSpec:
    """Pinhole camera with square pixels, looking straight down; the top of the image points to the drone's nose.

    The focal length keeps a lying person (0.4 m across the shoulders) at least 20 px wide in the default survey,
    also over the deepest pit 8.9 m below the camera. Over the highest hill, 3.9 m below it, the image still covers
    5.2 m across the survey lines.
    """

    width: int = 640
    height: int = 480
    focal_px: float = 480.0
    clip_near: float = 0.05
    clip_far: float = 200.0
    mount_pos: tuple[float, float, float] = (0.0, 0.0, -0.1)  # in the base_link frame [m]
    # (x, y, z, w) in the base_link frame, ROS convention (x right, y down, z forward): image right is the drone's right
    mount_rot_ros: tuple[float, float, float, float] = (0.70710678, -0.70710678, 0.0, 0.0)

    @property
    def cx(self) -> float:
        return 0.5 * self.width

    @property
    def cy(self) -> float:
        return 0.5 * self.height

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * self.width / self.focal_px))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * self.height / self.focal_px))

    @property
    def focal_length(self) -> float:
        """Focal length for Isaac Lab's ``PinholeCameraCfg``, in the unit of ``HORIZONTAL_APERTURE``."""
        return self.focal_px / self.width * HORIZONTAL_APERTURE

    def intrinsic_matrix(self) -> list[list[float]]:
        return [[self.focal_px, 0.0, self.cx], [0.0, self.focal_px, self.cy], [0.0, 0.0, 1.0]]

    def gsd(self, height_above_ground: float) -> float:
        """Size of a pixel on the ground [m]."""
        return float(height_above_ground) / self.focal_px

    def pixels(self, size_m: float, height_above_ground: float) -> float:
        """Size in the image [px] of something ``size_m`` long on the ground."""
        return float(size_m) / self.gsd(height_above_ground)

    def footprint(self, height_above_ground: float) -> tuple[float, float]:
        """Ground covered by the image width and by the image height [m]."""
        g = self.gsd(height_above_ground)
        return self.width * g, self.height * g

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.focal_px,
            "fy": self.focal_px,
            "cx": self.cx,
            "cy": self.cy,
            "K": self.intrinsic_matrix(),
            "hfov_deg": round(self.hfov_deg, 3),
            "vfov_deg": round(self.vfov_deg, 3),
            "clipping_range": [self.clip_near, self.clip_far],
            "mount_pos_base_link": list(self.mount_pos),
            "mount_rot_base_link_ros_xyzw": list(self.mount_rot_ros),
            "convention": "ROS optical frame: x right, y down, z forward; image top = drone nose (+X body)",
            "depth": "distance_to_image_plane [m] (z in the camera frame)",
        }


SAR_CAMERA = CameraSpec()


def quat_xyzw_to_matrix(q: ArrayLike) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def world_to_pixel(
    points_w: ArrayLike, cam_pos_w: ArrayLike, cam_quat_w_ros: ArrayLike, K: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2), u right and v down, and depths (N,) of world points (N, 3).

    The camera pose is the one Isaac Lab reports: ``pos_w`` and ``quat_w_ros`` (x, y, z, w). A depth is the distance
    to the image plane, so a point behind the camera has a negative one.
    """
    R = quat_xyzw_to_matrix(cam_quat_w_ros)
    pc = (np.asarray(points_w, dtype=float).reshape(-1, 3) - np.asarray(cam_pos_w, dtype=float)) @ R
    K = np.asarray(K, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    return uv, pc[:, 2]


def pixel_to_world(
    uv: ArrayLike, depth: ArrayLike, cam_pos_w: ArrayLike, cam_quat_w_ros: ArrayLike, K: ArrayLike
) -> np.ndarray:
    """World points (N, 3) of pixels (N, 2) with their depths (N,): the inverse of :func:`world_to_pixel`."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    d = np.asarray(depth, dtype=float).reshape(-1)
    K = np.asarray(K, dtype=float)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
    pc = np.column_stack([x, y, d])
    return pc @ quat_xyzw_to_matrix(cam_quat_w_ros).T + np.asarray(cam_pos_w, dtype=float)
