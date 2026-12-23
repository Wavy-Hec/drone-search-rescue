"""The recorded drives the C++ SLAM is tested on (``lidar_slam/``): one line per scan.

``name.log`` starts with ``angle_min angle_step range_min range_max sensor_x sensor_y`` [rad, m], then for every scan
``t odom_x odom_y odom_yaw range_0 range_1 ...``, ``inf`` for a ray that met nothing. ``name.truth.tum`` holds where
the robot really was, ``t x y z qx qy qz qw`` (the TUM format), in a file of its own so that no SLAM can read it.
Both start in the same frame: the odometry starts at the true pose.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from drone_lab.teaming.localization import DriftingOdometry, OdometryDriftCfg, integrate_pose, wrap_angle

__all__ = ["DriveLog", "tum_line"]


def tum_line(t: float, pose: np.ndarray) -> str:
    return f"{t:.3f} {pose[0]:.6f} {pose[1]:.6f} 0 0 0 {math.sin(pose[2] / 2):.9f} {math.cos(pose[2] / 2):.9f}\n"


class DriveLog:
    """Writes the two files of one drive, and makes up the errors of the robot's sensors on the way.

    Every scan is written at once: ``name.log`` may be a named pipe with ``play_log`` at the other end.
    """

    def __init__(
        self,
        name: Path,
        rays: int = 360,
        range_min: float = 0.1,
        range_max: float = 8.0,
        sensor: tuple[float, float] = (0.12, 0.0),
        *,
        range_noise: float = 0.015,
        range_noise_share: float = 0.0,
        drift: float = 1.0,
        seed: int = 0,
    ):
        self.angles = -math.pi + 2.0 * math.pi * np.arange(rays) / rays
        """Direction of each ray in the robot's frame [rad]."""
        self.range_max = range_max
        self.noise = (range_noise, range_noise_share)
        self.rng = np.random.default_rng(seed)
        self.odometer = DriftingOdometry(OdometryDriftCfg().scaled(drift), self.rng)
        self.odometry: np.ndarray | None = None
        """Where the odometry puts the robot now: x, y, yaw."""
        self._last: tuple[float, np.ndarray] | None = None
        self._log = open(f"{name}.log", "w")  # noqa: SIM115 (closed by __exit__)
        self._truth = open(f"{name}.truth.tum", "w")  # noqa: SIM115
        step = self.angles[1] - self.angles[0]
        self._log.write(f"{self.angles[0]:.9f} {step:.9f} {range_min} {range_max} {sensor[0]} {sensor[1]}\n")

    def __enter__(self) -> DriveLog:
        return self

    def __exit__(self, *_) -> None:
        self._truth.close()  # first: closing a pipe that nobody reads any more fails
        self._log.close()

    def add(self, t: float, pose: np.ndarray, ranges: np.ndarray) -> None:
        """One scan: the true pose ``x, y, yaw`` at time ``t`` and the true ranges. The odometry measures the motion
        since the last scan, with its drift; the ranges get their noise."""
        pose = np.asarray(pose, dtype=float)
        if self._last is None:
            self.odometry = pose.copy()
        else:
            before, last = self._last
            dt = round(t - before, 6)
            c, s = math.cos(last[2]), math.sin(last[2])
            dx, dy = (pose[:2] - last[:2]) / dt
            turn = wrap_angle(pose[2] - last[2]) / dt
            self.odometry = integrate_pose(
                self.odometry, *self.odometer.measure(c * dx + s * dy, -s * dx + c * dy, turn), dt
            )
        self._last = (t, pose)
        noise, share = self.noise
        ranges = ranges + self.rng.normal(0.0, noise + share * np.minimum(ranges, self.range_max))
        self._log.write(f"{t:.3f} {self.odometry[0]:.6f} {self.odometry[1]:.6f} {self.odometry[2]:.6f} ")
        self._log.write(" ".join(f"{r:.4f}" for r in ranges) + "\n")
        self._log.flush()
        self._truth.write(tum_line(t, pose))
