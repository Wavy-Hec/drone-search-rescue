"""Keeps walking robots at the speed that the pilot wants."""

from __future__ import annotations

import numpy as np


class SpeedControl:
    """Makes up for the small errors of a walking policy.

    A robot that is told to go straight on may drift a little to the side, or be a little too slow. This adds up how far
    each robot has fallen behind, and asks for so much more. Only a little: with three times this gain the robots got a
    jolt whenever the pilot changed its mind, and some fell.
    """

    GAIN = 1.0  # so much faster for being a metre behind [1/s]
    MOST = np.array([0.15, 0.15, 0.25])  # more does not count [m, m, rad]: a robot that was held must not run off
    LIMIT = 1.0  # the walking policies were not trained for more [m/s, rad/s]
    LEAST = 0.12  # they cannot tell less from standing [m/s and rad/s together]

    def __init__(self, robots: int, dt: float):
        self.dt = dt
        self.behind = np.zeros((robots, 3))  # [m, m, rad]

    def __call__(self, wanted: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """What to tell the robots. A row is a robot: forwards and to the left [m/s], turning to the left [rad/s]."""
        self.behind = np.clip(self.behind + self.dt * (wanted - measured), -self.MOST, self.MOST)
        told = np.clip(wanted + self.GAIN * self.behind, -self.LIMIT, self.LIMIT)
        size = np.linalg.norm(told, axis=1, keepdims=True)
        stands = (wanted == 0.0).all(axis=1, keepdims=True) | (size < self.LEAST / 2)
        return np.where(stands, 0.0, told * np.maximum(self.LEAST / np.maximum(size, 1e-9), 1.0))
