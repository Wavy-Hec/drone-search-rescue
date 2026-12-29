"""Keeps walking robots at the speed that the pilot wants."""

from __future__ import annotations

import numpy as np


class SpeedControl:
    """Makes up for the small errors of a walking policy, and spares it jolts.

    A robot that is told to go straight on may drift a little to the side, or be a little too slow. This adds up how far
    each robot has fallen behind, and asks for so much more.

    The pilot changes its mind from one moment to the next. A robot that turned to the right on the spot and at once had
    to go on and turn to the left fell once in a hundred times. So a robot may stop at once, but it starts gently.
    """

    GAIN = 1.0  # so much faster for being a metre behind [1/s]
    MOST = np.array([0.15, 0.15, 0.25])  # more does not count [m, m, rad]: a robot that was held must not run off
    LIMIT = 1.0  # the walking policies were not trained for more [m/s, rad/s]
    LEAST = 0.12  # they cannot tell less from standing [m/s and rad/s together]
    START = np.array([2.5, 2.5, 5.0])  # it is told to go faster only so quickly [m/s2, m/s2, rad/s2]

    def __init__(self, robots: int, dt: float):
        self.dt = dt
        self.behind = np.zeros((robots, 3))  # [m, m, rad]
        self.told = np.zeros((robots, 3))

    def __call__(self, wanted: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """What to tell the robots. A row is a robot: forwards and to the left [m/s], turning to the left [rad/s]."""
        self.behind = np.clip(self.behind + self.dt * (wanted - measured), -self.MOST, self.MOST)
        told = np.clip(wanted + self.GAIN * self.behind, -self.LIMIT, self.LIMIT)
        told[(wanted == 0.0).all(axis=1)] = 0.0
        at_once = np.clip(told, np.minimum(self.told, 0.0), np.maximum(self.told, 0.0))  # slowing down
        self.told = at_once + np.clip(told - at_once, -self.START * self.dt, self.START * self.dt)
        size = np.linalg.norm(self.told, axis=1, keepdims=True)
        return np.where(size < self.LEAST / 2, 0.0, self.told * np.maximum(self.LEAST / np.maximum(size, 1e-9), 1.0))
