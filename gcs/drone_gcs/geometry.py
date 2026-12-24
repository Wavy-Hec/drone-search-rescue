# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Rotations, camera conventions and the pinhole camera (numpy only, the simulator side uses it too).

* Quaternions are (w, x, y, z) and rotate local vectors into the world. Isaac Lab 3.0 stores (x, y, z, w).
* World: x east, y north, z up. Body: x forward, y left, z up. Camera: x right, y down, z into the scene (ROS optical).
* Detection boxes are in continuous image coordinates, where pixel ``u`` covers ``[u, u+1)``. The camera's methods take
  pixel indices and add ``pixel_center``: 0.5 as in Isaac Lab, where ``cx = W/2``, or 0 for an OpenCV-style K.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

# Isaac Lab's "world" camera convention (x forward, y left, z up) and the OpenGL / USD one (x right, y up, z backward)
# to ROS optical, multiplied from the right.
Q_WORLDCONV_TO_ROS = np.array([0.5, -0.5, 0.5, -0.5])
Q_OPENGL_TO_ROS = np.array([0.0, 1.0, 0.0, 0.0])
# A camera looking straight down with the image top towards the nose. The columns are its axes in the body frame.
C_BODY_TO_NADIR_CAM = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def quat_xyzw_to_wxyz(q: ArrayLike) -> np.ndarray:
    """Isaac Lab's order to the order used here."""
    q = np.asarray(q, dtype=np.float64)
    return q[..., [3, 0, 1, 2]]


def quat_wxyz_to_xyzw(q: ArrayLike) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q[..., [1, 2, 3, 0]]


def quat_normalize(q: ArrayLike) -> np.ndarray:
    """Unit quaternion(s) along the last axis (a zero quaternion stays zero)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n > 0, n, 1.0)


def quat_to_matrix(q: ArrayLike) -> np.ndarray:
    w, x, y, z = np.moveaxis(quat_normalize(q), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def matrix_to_quat(R: ArrayLike) -> np.ndarray:
    """Quaternion with w >= 0 of one 3 x 3 matrix."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = quat_normalize(np.array(q))
    return -q if q[0] < 0 else q


def quat_multiply(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """The rotation ``b`` followed by ``a``."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """From ZYX (yaw-pitch-roll) Euler angles [rad]."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def euler_from_quat(q: ArrayLike) -> tuple[float, float, float]:
    """ZYX angles ``(roll, pitch, yaw)`` [rad]."""
    w, x, y, z = quat_normalize(q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def yaw_from_quat(q: ArrayLike) -> float:
    """Yaw [rad]: 0 = east, counter-clockwise."""
    return euler_from_quat(q)[2]


def compass_heading_deg(yaw: float) -> float:
    """Compass heading [deg] (0 = north, clockwise) of a yaw [rad]."""
    return (90.0 - math.degrees(yaw)) % 360.0


def camera_quat_to_ros(q_wxyz: ArrayLike, convention: str = "ros") -> np.ndarray:
    """Camera orientation in Isaac Lab's ``"world"``, ``"opengl"`` or ``"ros"`` convention -> ROS optical."""
    q = quat_normalize(q_wxyz)
    if convention == "ros":
        return q
    if convention == "world":
        return quat_multiply(q, Q_WORLDCONV_TO_ROS)
    if convention == "opengl":
        return quat_multiply(q, Q_OPENGL_TO_ROS)
    raise ValueError(f"unknown camera convention {convention!r}")


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """K for square pixels and a principal point in the image centre."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])


class PinholeCamera:
    """A camera with rotation ``R_wc`` (ROS optical -> world) at ``t_wc`` [m, world]."""

    def __init__(
        self, K: ArrayLike, width: int, height: int, R_wc: ArrayLike, t_wc: ArrayLike, pixel_center: float = 0.5
    ):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.K_inv = np.linalg.inv(self.K)
        self.width, self.height = int(width), int(height)
        self.R = np.asarray(R_wc, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(t_wc, dtype=np.float64).reshape(3)
        self.pixel_center = float(pixel_center)

    @property
    def fx(self) -> float:
        """Focal length [px]."""
        return float(self.K[0, 0])

    @property
    def quat(self) -> np.ndarray:
        return matrix_to_quat(self.R)

    @property
    def optical_axis(self) -> np.ndarray:
        return self.R[:, 2].copy()

    def nadir_angle_deg(self) -> float:
        """Angle between the optical axis and straight down."""
        return math.degrees(math.acos(max(-1.0, min(1.0, -float(self.R[2, 2])))))

    def rays(self, u: ArrayLike, v: ArrayLike) -> np.ndarray:
        """World directions (N, 3) through the pixels, scaled so that ``t + depth * ray`` is the point seen there."""
        u = np.asarray(u, dtype=np.float64).reshape(-1) + self.pixel_center
        v = np.asarray(v, dtype=np.float64).reshape(-1) + self.pixel_center
        pix = np.stack([u, v, np.ones_like(u)], 0)
        return (self.R @ (self.K_inv @ pix)).T

    def backproject(self, u: ArrayLike, v: ArrayLike, depth: ArrayLike) -> np.ndarray:
        """World points (N, 3) of pixels with their depth [m], the distance to the image plane."""
        d = np.asarray(depth, dtype=np.float64).reshape(-1, 1)
        return self.t + d * self.rays(u, v)

    def project(self, points: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel coordinates u, v and depth of world points (N, 3), the inverse of :meth:`backproject`: a pixel centre
        is an integer."""
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        pc = (P - self.t) @ self.R  # = R^T (P - t)
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (self.K @ (pc.T / z)).T
        return uv[:, 0] - self.pixel_center, uv[:, 1] - self.pixel_center, z

    def corner_pixels(self) -> tuple[np.ndarray, np.ndarray]:
        """u and v of the four image corners, clockwise from the top left."""
        w, h = self.width - 1, self.height - 1
        return np.array([0, w, w, 0], float), np.array([0, 0, h, h], float)
