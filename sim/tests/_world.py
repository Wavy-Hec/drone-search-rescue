"""A small synthetic world for the CPU tests of the robot's own sensing (numpy only).

* :class:`World`: terrain given as a function ``z(x, y)``, boxes standing on it (or prisms of any outline), the
  drone's view of it (the bare terrain on a grid, as the drone's mapping rays see it, and the top of whatever stands
  in each cell, as its camera sees it), a 3-D range sensor that ray-marches the world, and the policy's height
  scanner (a yaw-aligned grid of points under the robot that sees the terrain only, as in the simulator).
* :class:`Walker`: a kinematic robot under a velocity command with a first-order lag, like a legged robot under
  its locomotion policy.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from drone_lab.mapping import GridSpec

Box = tuple[float, float, float, float, float]
"""``(x0, x1, y0, y1, height)``: a box standing on the terrain [m]."""

Prism = tuple[np.ndarray, float]
"""``(outline (K, 2), top)``: an object of any outline, up to the height ``top`` [m, world]."""


def flat(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.zeros(np.broadcast(x, y).shape)


def bumps(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rolling ground with features of about a metre and a few ledges: something for a height scan to lock on to."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = 0.25 * np.sin(1.3 * x) * np.cos(0.9 * y) + 0.15 * np.sin(0.7 * x + 2.1 * y) + 0.1 * np.cos(2.3 * x - 1.1 * y)
    return z + 0.12 * (np.sin(0.45 * x) > 0.6)


@dataclass
class World:
    terrain: Callable[[np.ndarray, np.ndarray], np.ndarray] = flat
    boxes: list[Box] = field(default_factory=list)
    prisms: list[Prism] = field(default_factory=list)

    def surface(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Height of the top of whatever is at ``(x, y)``: the terrain, or an object on it [m]."""
        from drone_lab.teaming.traversability import points_in_polygon

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = self.terrain(x, y)
        for x0, x1, y0, y1, h in self.boxes:
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            z = np.where(inside, np.maximum(z, self.terrain(0.5 * (x0 + x1), 0.5 * (y0 + y1)) + h), z)
        for outline, top in self.prisms:
            lo, hi = outline.min(axis=0), outline.max(axis=0)
            near = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            if near.any():
                inside = np.zeros(x.shape, dtype=bool)
                inside[near] = points_in_polygon(x[near], y[near], outline)
                z = np.where(inside, np.maximum(z, top), z)
        return z

    def drone_map(self, grid: GridSpec, supersample: int = 3) -> np.ndarray:
        """The bare terrain on ``grid``, each cell the mean of a few samples (what the drone's mapping rays give)."""
        return self._samples(self.terrain, grid, supersample).mean(axis=(1, 3))

    def drone_surface(self, grid: GridSpec, supersample: int = 3) -> np.ndarray:
        """The top of whatever stands in each cell of ``grid``, the highest of a few samples (what the drone's camera
        gives: the surface map of a ground-station report)."""
        return self._samples(self.surface, grid, supersample).max(axis=(1, 3))

    def drone_obstacles(self, grid: GridSpec, min_height_m: float = 0.2) -> np.ndarray:
        """The drone's obstacle cells on ``grid``: its surface map against its terrain map, as the rescue finale
        compares them (:func:`drone_lab.teaming.inputs.surface_obstacles`)."""
        from drone_lab.teaming.inputs import surface_obstacles

        return surface_obstacles(self.drone_map(grid), self.drone_surface(grid), min_height_m)

    @staticmethod
    def _samples(height: Callable[[np.ndarray, np.ndarray], np.ndarray], grid: GridSpec, k: int) -> np.ndarray:
        """``height`` at ``k x k`` points spread over every cell of ``grid``: ``(ny, k, nx, k)``."""
        offs = (np.arange(k) + 0.5) / k * grid.resolution
        xs = grid.x_min + np.arange(grid.nx)[:, None] * grid.resolution + offs[None, :]
        ys = grid.y_min + np.arange(grid.ny)[:, None] * grid.resolution + offs[None, :]
        yy, xx = np.meshgrid(ys.ravel(), xs.ravel(), indexing="ij")
        return height(xx, yy).reshape(grid.ny, k, grid.nx, k)

    def lidar(
        self,
        origin: np.ndarray,
        *,
        channels: int = 12,
        vertical_deg: tuple[float, float] = (-40.0, 10.0),
        horizontal_step_deg: float = 4.0,
        max_range: float = 8.0,
        step: float = 0.04,
    ) -> np.ndarray:
        """Hits ``(R, 3)`` of a 360-degree range sensor at ``origin`` (rays marched in ``step`` increments, then
        refined by bisection); misses are inf."""
        v = np.radians(np.linspace(*vertical_deg, channels))
        h = np.radians(np.arange(-180.0, 180.0, horizontal_step_deg))
        vv, hh = np.meshgrid(v, h, indexing="ij")
        d = np.column_stack([(np.cos(vv) * np.cos(hh)).ravel(), (np.cos(vv) * np.sin(hh)).ravel(), np.sin(vv).ravel()])
        t = np.arange(step, max_range + 1e-9, step)
        p = origin[None, None, :] + t[None, :, None] * d[:, None, :]
        below = p[..., 2] <= self.surface(p[..., 0], p[..., 1])
        hit = below.any(axis=1)
        first = np.argmax(below, axis=1)
        lo = np.where(first > 0, t[np.maximum(first - 1, 0)], 0.0)
        hi = t[first]
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            q = origin[None, :] + mid[:, None] * d
            under = q[:, 2] <= self.surface(q[:, 0], q[:, 1])
            hi = np.where(under, mid, hi)
            lo = np.where(under, lo, mid)
        out = origin[None, :] + hi[:, None] * d
        out[~hit] = np.inf
        return out

    def height_scan(self, xy: np.ndarray, yaw: float, size=(1.6, 1.0), resolution: float = 0.1) -> np.ndarray:
        """The policy's height scanner: terrain points ``(K, 3)`` on a yaw-aligned grid around the robot (it sees the
        terrain only, like the simulator's)."""
        gx = np.arange(-0.5 * size[0], 0.5 * size[0] + 1e-9, resolution)
        gy = np.arange(-0.5 * size[1], 0.5 * size[1] + 1e-9, resolution)
        px, py = np.meshgrid(gx, gy)
        c, s = math.cos(yaw), math.sin(yaw)
        wx = xy[0] + c * px.ravel() - s * py.ravel()
        wy = xy[1] + s * px.ravel() + c * py.ravel()
        return np.column_stack([wx, wy, self.terrain(wx, wy)])


@dataclass
class Walker:
    """Kinematic robot: the commanded body velocities, reached with a first-order lag."""

    xy: np.ndarray
    yaw: float
    lag_s: float = 0.15
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Body ``(vx, vy, yaw rate)`` [m/s, rad/s]."""

    def step(self, command: tuple[float, float, float], dt: float) -> None:
        self.velocity += (np.asarray(command, dtype=float) - self.velocity) * min(1.0, dt / self.lag_s)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy, wz = self.velocity
        self.xy = self.xy + np.array([c * vx - s * vy, s * vx + c * vy]) * dt
        self.yaw = float((self.yaw + wz * dt + math.pi) % (2.0 * math.pi) - math.pi)

    @property
    def velocity_world(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy, _ = self.velocity
        return np.array([c * vx - s * vy, s * vx + c * vy])
