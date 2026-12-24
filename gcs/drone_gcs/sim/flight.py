"""The path of a survey and a simple drone that flies it.

The drone follows a carrot: a point that moves along the path at cruise speed but waits when the drone falls behind.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..geometry import quat_from_euler
from ..mapping import area_tuple

G = 9.81
OVERSHOOT = 2.0  # m the survey lines go past the area
MAX_LEAD = 2.5  # m between drone and carrot at which the carrot waits
MAX_ACCEL = 2.5  # m/s^2
VELOCITY_TAU = 0.5  # s for the velocity to follow its command
TILT_TAU = 0.15  # s for roll and pitch
POSITION_GAIN = 0.8  # 1/s
MAX_YAW_RATE = math.radians(90.0)


def lawnmower(area: Any, spacing: float, z: float, direction: str = "x") -> np.ndarray:
    """Waypoints (N, 3) of parallel lines along ``direction``, at most ``spacing`` apart, flown back and forth."""
    x0, x1, y0, y1 = area_tuple(area)
    if direction == "y":
        return lawnmower((y0, y1, x0, x1), spacing, z)[:, [1, 0, 2]]
    lo, hi = y0 + spacing / 2, y1 - spacing / 2
    n = max(1, int(math.ceil((hi - lo) / spacing - 1e-9)) + 1)
    ys = np.linspace(lo, hi, n) if n > 1 else [0.5 * (y0 + y1)]
    ends = (x0 - OVERSHOOT, x1 + OVERSHOOT)
    waypoints = []
    for i, y in enumerate(ys):
        start, stop = ends if i % 2 == 0 else reversed(ends)
        waypoints += [(start, y, z), (stop, y, z)]
    return np.array(waypoints, dtype=np.float64)


class CarrotFlight:
    """The drone: position ``p``, velocity ``v`` and attitude in the world frame, [m], [m/s] and [rad].

    It turns towards the direction of travel and tilts as its acceleration demands."""

    def __init__(self, path: ArrayLike, speed: float = 3.0):
        self.path = np.asarray(path, dtype=np.float64)
        self.speed = speed
        segments = np.diff(self.path, axis=0)
        self.seg_len = np.linalg.norm(segments, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])  # path length at every waypoint
        self.length = float(self.cum[-1])
        self.s = 0.0  # path length at the carrot
        self.p = self.path[0].copy()
        self.v = np.zeros(3)
        self.yaw = math.atan2(segments[0, 1], segments[0, 0])
        self.roll = self.pitch = 0.0
        self.t = 0.0
        self.done = False

    def carrot(self) -> tuple[np.ndarray, int]:
        """The carrot's position and the path segment it is on."""
        k = int(np.clip(np.searchsorted(self.cum, self.s, side="right") - 1, 0, len(self.seg_len) - 1))
        f = (self.s - self.cum[k]) / self.seg_len[k]
        return self.path[k] + np.clip(f, 0, 1) * (self.path[k + 1] - self.path[k]), k

    def step(self, dt: float) -> None:
        """Move the carrot and the drone on by ``dt`` seconds."""
        carrot, k = self.carrot()
        if np.linalg.norm(carrot - self.p) < MAX_LEAD:
            self.s = min(self.length, self.s + self.speed * dt)
            carrot, k = self.carrot()
        v_des = POSITION_GAIN * (carrot - self.p)
        if self.s < self.length:
            v_des = v_des + self.speed * ((self.path[k + 1] - self.path[k]) / self.seg_len[k])
        a = (_limit(v_des, 1.3 * self.speed) - self.v) / VELOCITY_TAU
        a = _limit(a, MAX_ACCEL)
        self.v = self.v + a * dt
        self.p = self.p + self.v * dt
        self.t += dt

        if math.hypot(self.v[0], self.v[1]) > 1.0:
            turn = (math.atan2(self.v[1], self.v[0]) - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw += float(np.clip(turn, -MAX_YAW_RATE * dt, MAX_YAW_RATE * dt))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        forward = a[0] * c + a[1] * s
        left = -a[0] * s + a[1] * c
        alpha = min(1.0, dt / TILT_TAU)
        self.pitch += alpha * (math.atan2(forward, G) - self.pitch)
        self.roll += alpha * (-math.atan2(left, G) - self.roll)

        at_goal = np.linalg.norm(self.path[-1] - self.p) < 0.3 and np.linalg.norm(self.v) < 0.3
        self.done = self.done or bool(self.s >= self.length and at_goal)

    @property
    def quat(self) -> np.ndarray:
        """Orientation (w, x, y, z), body (x forward, y left, z up) to world."""
        return quat_from_euler(self.roll, self.pitch, self.yaw)

    @property
    def wp_index(self) -> int:
        """The waypoint the drone is heading for."""
        return self.carrot()[1] + 1


def _limit(v: np.ndarray, length: float) -> np.ndarray:
    """``v``, shortened to ``length`` if it is longer."""
    n = np.linalg.norm(v)
    return v * (length / n) if n > length else v
