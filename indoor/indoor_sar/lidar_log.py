"""The recorded drives for the C++ SLAM (``lidar_slam/``): two text files, what the robot measured and where it was.

``name.log`` starts with ``angle_min angle_step range_min range_max sensor_x sensor_y time_step`` [rad, m, s]. Then
every scan is a line ``t odom_x odom_y odom_yaw range_0 range_1 ...``, with ``inf`` for a ray that met nothing.
``t`` and the odometry belong to the first ray, and every other ray is ``time_step`` later than the one before; 0 is a
laser that measures all of them in one moment.

Before a scan there can be a line ``picture``. Then comes ``person score x y x y ...`` for everybody a detector has
found in it: how sure it is, from 0 to 1, and points of them on the floor, as the robot sees them [m]. And ``obstacles x
y x y ...`` are points of everything that lies on the floor, whether the detector knows it or not.

``name.truth.tum`` holds the true poses as ``t x y z qx qy qz qw``, the TUM format. The odometry starts at the true
pose, so both files are in the same frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TextIO

import numpy as np

from drone_lab.teaming.localization import DriftingOdometry, OdometryDriftCfg, integrate_pose, wrap_angle

from .people import Shot

RANGE_MIN = 0.1  # [m]


class DriveLog:
    """Writes the two files of one drive, and adds the errors of the laser and the odometry.

    Every scan is written at once: ``name.log`` may be a named pipe with ``play_log`` at the other end. ``reader`` gets
    the same lines as ``name.log``, for example a :class:`~indoor_sar.pilot.Pilot`.
    """

    def __init__(
        self,
        name: Path,
        rays: int = 360,
        range_max: float = 8.0,
        sensor: tuple[float, float] = (0.12, 0.0),
        time_step: float = 0.0,
        *,
        range_noise: float = 0.015,
        range_noise_share: float = 0.0,
        drift: float = 1.0,
        seed: int = 0,
        reader: TextIO | None = None,
    ):
        self.angles = -math.pi + 2.0 * math.pi * np.arange(rays) / rays  # of the rays, in the robot's frame [rad]
        self.range_max = range_max
        self.time_step = time_step
        self.range_noise, self.range_noise_share = range_noise, range_noise_share
        self.rng = np.random.default_rng(seed)
        self.odometer = DriftingOdometry(OdometryDriftCfg().scaled(drift), self.rng)
        self.odometry: np.ndarray | None = None  # where the odometry puts the robot now: x, y, yaw
        self.speed = np.zeros(3)  # what it measured since the scan before: forwards, to the left [m/s], turning [rad/s]
        self._last: tuple[float, np.ndarray] | None = None  # time and true pose of the last scan
        self._log = open(f"{name}.log", "w")  # noqa: SIM115 (closed by __exit__)
        self._truth = open(f"{name}.truth.tum", "w")  # noqa: SIM115
        self._reader = reader
        step = self.angles[1] - self.angles[0]
        head = f"{self.angles[0]:.9f} {step:.9f} {RANGE_MIN} {range_max} {sensor[0]} {sensor[1]} {time_step:.9f}"
        self._write(head)

    def _write(self, line: str) -> None:
        for file in (self._log, self._reader) if self._reader else (self._log,):
            file.write(line + "\n")
            file.flush()

    def __enter__(self) -> DriveLog:
        return self

    def __exit__(self, *_) -> None:
        self._truth.close()  # first: closing a pipe that nobody reads any more fails
        self._log.close()

    def picture(self, shot: Shot) -> None:
        """Note what the camera has seen just before the next scan."""
        self._write("picture")
        for score, points in shot.people:
            self._write("person " + " ".join(f"{v:.3f}" for v in (score, *points.ravel())))
        self._write("obstacles " + " ".join(f"{v:.3f}" for v in shot.obstacles.ravel()))

    def add(self, t: float, pose: np.ndarray, ranges: np.ndarray) -> None:
        """Write one scan, given the true pose ``x, y, yaw`` at time ``t`` and the true ranges."""
        pose = np.array(pose, dtype=float)  # a copy: whoever moves the robot may go on with the same array
        if self._last is None:
            self.odometry = pose.copy()
        else:
            before, last = self._last
            dt = round(t - before, 6)
            turn = wrap_angle(pose[2] - last[2]) / dt
            middle = last[2] + 0.5 * turn * dt  # the heading that integrate_pose() goes along
            c, s = math.cos(middle), math.sin(middle)
            vx, vy = (pose[:2] - last[:2]) / dt
            self.speed = np.array(self.odometer.measure(c * vx + s * vy, -s * vx + c * vy, turn))
            self.odometry = integrate_pose(self.odometry, *self.speed, dt)
        self._last = (t, pose)
        spread = self.range_noise + self.range_noise_share * np.minimum(ranges, self.range_max)
        ranges = ranges + self.rng.normal(0.0, spread)
        odometry = f"{self.odometry[0]:.6f} {self.odometry[1]:.6f} {self.odometry[2]:.6f}"
        self._write(f"{t:.3f} {odometry} " + " ".join(f"{r:.4f}" for r in ranges))
        half = pose[2] / 2
        self._truth.write(f"{t:.3f} {pose[0]:.6f} {pose[1]:.6f} 0 0 0 {math.sin(half):.9f} {math.cos(half):.9f}\n")
