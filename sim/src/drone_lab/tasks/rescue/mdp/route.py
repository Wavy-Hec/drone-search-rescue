"""A route over the terrain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Route:
    """Points of a route with the terrain height under them. Units are metres in the world frame."""

    xy: np.ndarray  # (K, 2)
    s: np.ndarray  # arclength at the points (K,)
    z: np.ndarray  # terrain height (K,)
    final_leg_m: float = 0.0  # straight piece at the end (0: none)

    @classmethod
    def from_points(cls, xy: np.ndarray, z: np.ndarray, final_leg_m: float = 0.0) -> Route:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        return cls(xy, s, np.asarray(z, dtype=float).ravel(), float(final_leg_m))

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def point_at(self, s: float) -> tuple[float, float, float]:
        """``(x, y, terrain z)`` at arclength ``s``."""
        x, y, z = (float(np.interp(s, self.s, values)) for values in (self.xy[:, 0], self.xy[:, 1], self.z))
        return x, y, z

    def pose_at(self, s: float) -> tuple[float, float, float, float]:
        """``(x, y, terrain z, yaw)`` at arclength ``s``, facing along the next half metre of the route."""
        s = float(np.clip(s, 0.0, self.length))
        position = self.point_at(s)
        ahead = min(s + 0.5, self.length)
        if ahead - s < 1e-3:  # at the end: along the last half metre
            s = max(0.0, ahead - 0.5)
        (x0, y0, _), (x1, y1, _) = self.point_at(s), self.point_at(ahead)
        return *position, math.atan2(y1 - y0, x1 - x0)
