"""Makes walking robots go as fast as the pilot says, although their walking policy ignores small speeds."""

from __future__ import annotations

import numpy as np


class SpeedControl:
    """Makes walking robots go as fast as they are told.

    A walking policy ignores small speeds: told to go back at 0.05 m/s, it stands. This adds up how far each robot has
    fallen behind, and asks for more until it moves. So it goes in steps then, but at the wanted speed on average. It
    also brings a robot back that drifts to the side.
    """

    GAIN = 3.0  # so much faster for being a metre behind [1/s]
    MOST = np.array([0.15, 0.15, 0.25])  # more does not count [m, m, rad]: a robot that was held must not run off
    LIMIT = 1.0  # the walking policies were not trained for more [m/s, rad/s]

    def __init__(self, robots: int, dt: float):
        self.dt = dt
        self.behind = np.zeros((robots, 3))  # [m, m, rad]

    def __call__(self, wanted: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """What to tell the robots. A row is a robot: forwards and to the left [m/s], turning to the left [rad/s]."""
        self.behind = np.clip(self.behind + self.dt * (wanted - measured), -self.MOST, self.MOST)
        told = np.clip(wanted + self.GAIN * self.behind, -self.LIMIT, self.LIMIT)
        return np.where((wanted == 0.0).all(axis=1, keepdims=True), 0.0, told)  # to stand is to stand
