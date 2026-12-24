"""The robot's pose without GPS: odometry that drifts, corrected by matching what the robot senses to the drone's map.

Poses are ``(x [m], y [m], yaw [rad])`` in the world, yaw counter-clockwise from +x. Scan points are given in the
robot's yaw-aligned frame (x forward, y left, no tilt), their heights in the frame of the elevation map: the robot's
own height is taken as known.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from drone_lab.mapping import GridSpec


def wrap_angle(a: ArrayLike) -> np.ndarray | float:
    """Angle(s) wrapped to [-pi, pi) [rad]."""
    out = (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    return float(out) if out.ndim == 0 else out


def integrate_pose(pose: ArrayLike, vx: float, vy: float, wz: float, dt: float) -> np.ndarray:
    """The pose after moving for ``dt`` [s] with the yaw-frame velocities ``vx``, ``vy`` [m/s] and yaw rate ``wz``
    [rad/s] (midpoint rule)."""
    x, y, yaw = (float(v) for v in pose)
    mid = yaw + 0.5 * wz * dt
    c, s = math.cos(mid), math.sin(mid)
    return np.array([x + (c * vx - s * vy) * dt, y + (s * vx + c * vy) * dt, wrap_angle(yaw + wz * dt)])


@dataclass(frozen=True)
class OdometryDriftCfg:
    """How odometry drifts, as standard deviations. Scale and bias are drawn once per robot, noise for every sample."""

    speed_scale_sigma: float = 0.03  # relative error of the measured speeds
    yaw_rate_bias_sigma: float = 0.003  # [rad/s], what a cheap gyroscope has left after a calibration at rest
    velocity_noise_sigma: float = 0.05  # [m/s]
    yaw_rate_noise_sigma: float = 0.02  # [rad/s]

    def scaled(self, factor: float) -> OdometryDriftCfg:
        """Everything times ``factor``; 0 gives perfect odometry."""
        return OdometryDriftCfg(
            speed_scale_sigma=factor * self.speed_scale_sigma,
            yaw_rate_bias_sigma=factor * self.yaw_rate_bias_sigma,
            velocity_noise_sigma=factor * self.velocity_noise_sigma,
            yaw_rate_noise_sigma=factor * self.yaw_rate_noise_sigma,
        )


class DriftingOdometry:
    """What one robot's odometry reads, given its true velocities."""

    def __init__(self, cfg: OdometryDriftCfg, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.scale = 1.0 + rng.normal(0.0, cfg.speed_scale_sigma, size=2)  # of vx and vy
        self.bias = float(rng.normal(0.0, cfg.yaw_rate_bias_sigma))  # of the gyroscope [rad/s]

    def measure(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        """The measured ``(vx, vy, yaw rate)`` for the true ones, in the yaw frame [m/s, rad/s]."""
        c = self.cfg
        n = self.rng.normal(0.0, 1.0, size=3)
        return (
            float(self.scale[0] * vx + c.velocity_noise_sigma * n[0]),
            float(self.scale[1] * vy + c.velocity_noise_sigma * n[1]),
            float(wz + self.bias + c.yaw_rate_noise_sigma * n[2]),
        )


@dataclass(frozen=True)
class ObjectMatchCfg:
    """Settings of :meth:`MapLocalizer.correct_objects`; the search window is the one of :class:`LocalizerCfg`."""

    min_height_m: float = 0.2  # a hit counts when it is this far above the drone's elevation map
    max_range_m: float = 8.0  # and this close to the robot
    max_points: int = 200  # hits kept of a scan
    min_points: int = 20  # fewer hits near the drone's obstacle cells: no match
    distance_cap_m: float = 0.5  # distances to the nearest obstacle cell are capped here
    hit_noise_m: float = 0.1  # how far off the cells a hit may lie at the true pose
    effective_points: float = 20.0  # independent hits a scan counts as: hits on one object share its map error
    inlier_m: float = 0.1  # a hit this close to an obstacle cell is explained by the map
    min_inlier_fraction: float = 0.6  # with a smaller share explained the match is not trusted
    # The cells cover a little more than the objects, so a match is never better than this.
    min_sigma_xy_m: float = 0.2
    min_sigma_yaw_rad: float = math.radians(1.0)


@dataclass(frozen=True)
class LocalizerCfg:
    """Settings of :class:`MapLocalizer`."""

    initial_sigma_xy_m: float = 0.05  # the robot starts on a known spot, the landing pad
    initial_sigma_yaw_rad: float = 0.01
    bias_walk: float = 1e-4  # how fast the gyroscope bias may wander [rad/s per sqrt(s)]
    scale_correlation_m: float = 10.0  # the filter takes a speed scale error as constant over this distance
    scans: int = 5  # height scans matched together
    points_per_scan: int = 40  # points kept of each
    min_relief_m: float = 0.02  # RMS height around the best-fit plane; flatter ground says nothing
    max_unknown_fraction: float = 0.3  # of the scan points, on unknown map cells
    window_sigmas: float = 3.0  # half-width of the search window in standard deviations of the pose
    window_xy_m: tuple[float, float] = (0.3, 1.5)  # least and largest half-width
    window_yaw_rad: tuple[float, float] = (math.radians(1.5), math.radians(6.0))
    # The search grids have 2 n + 1 values per axis; the fine one spans one coarse step to each side.
    coarse_xy: int = 4
    coarse_yaw: int = 2
    fine_xy: int = 2
    fine_yaw: int = 2
    residual_cap_m: float = 0.2  # height differences are capped here, so a few wrong map cells cannot pull the match
    height_noise_m: float = 0.04  # height error of a matched point
    effective_points: float = 25.0  # independent points the scans count as: they overlap, and map errors are smooth
    # A direction is left to the odometry when the weights spread along it by more than this share of the spread (as a
    # variance) that equal weights would have.
    flat_fraction: float = 0.5
    min_sigma_xy_m: float = 0.03  # a match is never better than this
    min_sigma_yaw_rad: float = math.radians(0.5)
    objects: ObjectMatchCfg = field(default_factory=ObjectMatchCfg)


@dataclass
class MatchResult:
    """What one match against the map did."""

    # Why the odometry was kept, empty when the match was applied: no_scan (nothing to match), unknown (too much of the
    # scans off the known map), flat (nothing to lock on to), edge (best at the edge of the search window), few (too
    # few hits near the obstacle cells) or mismatch (the map does not explain the hits).
    reason: str = ""
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)  # applied to the pose [m, m, rad]
    sigma_m: float = math.nan  # of the match in its best-known direction
    relief_m: float = math.nan  # height match: RMS height of the map under the scans, around their best-fit plane
    hits: int = 0  # object match: hits used
    inlier_fraction: float = math.nan  # object match: share of the hits on obstacle cells at the matched pose

    @property
    def applied(self) -> bool:
        return not self.reason


class _GridLookup:
    """Bilinear values of a grid map at world points of any shape; NaN next to unknown cells and off the map."""

    def __init__(self, z: np.ndarray, grid: GridSpec):
        self.grid = grid
        self.z = np.pad(np.asarray(z, dtype=float), 1, constant_values=np.nan)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = self.grid
        fx = (x - g.x_min) / g.resolution - 0.5
        fy = (y - g.y_min) / g.resolution - 0.5
        x0 = np.floor(fx)
        y0 = np.floor(fy)
        tx = fx - x0
        ty = fy - y0
        # indices into the padded map: points off the map land on its unknown ring
        ix = np.clip(x0.astype(np.int64) + 1, 0, g.nx)
        iy = np.clip(y0.astype(np.int64) + 1, 0, g.ny)
        z = self.z
        top = (1.0 - tx) * z[iy, ix] + tx * z[iy, ix + 1]
        bottom = (1.0 - tx) * z[iy + 1, ix] + tx * z[iy + 1, ix + 1]
        return (1.0 - ty) * top + ty * bottom


def _pick_evenly(count: int, keep: int) -> np.ndarray:
    """Indices of at most ``keep`` of ``count`` points, evenly spread."""
    if count <= keep:
        return np.arange(count)
    return np.round(np.linspace(0, count - 1, keep)).astype(int)


def _obstacle_distance(obstacles: np.ndarray, grid: GridSpec) -> _GridLookup:
    """Distance to the nearest cell of the mask ``obstacles`` [m]; NaN everywhere when it is empty."""
    if obstacles.dtype != bool or obstacles.shape != grid.shape:
        raise ValueError(
            f"obstacles must be a boolean mask of shape {grid.shape}, not {obstacles.dtype} {obstacles.shape}"
        )
    if not obstacles.any():
        return _GridLookup(np.full(grid.shape, np.nan), grid)
    # half a cell less than between the centres: a hit anywhere in an obstacle cell is on it
    cells = np.maximum(ndimage.distance_transform_edt(~obstacles) - 0.5, 0.0)
    return _GridLookup(cells * grid.resolution, grid)


def _place(points: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World x and y, each ``(C, P)``, of the points ``(P, 2)`` seen from every pose ``(C, 3)``."""
    c = np.cos(poses[:, 2])[:, None]
    s = np.sin(poses[:, 2])[:, None]
    x = poses[:, 0, None] + c * points[:, 0] - s * points[:, 1]
    y = poses[:, 1, None] + s * points[:, 0] + c * points[:, 1]
    return x, y


def _pose_grid(steps: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Pose offsets ``(C, 3)``: ``2 n + 1`` values from ``-half`` to ``half`` on every axis."""
    axes = [np.linspace(-h, h, 2 * n + 1) for n, h in zip(steps, half, strict=True)]
    return np.column_stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")])


def _weights(errors: np.ndarray, effective_points: float, noise_m: float) -> np.ndarray:
    """Likelihood of each pose, normalised, from its mean squared error [m^2] over ``effective_points`` independent
    points with the error ``noise_m``; 0 where the error is inf."""
    ok = np.isfinite(errors)
    w = np.zeros_like(errors)
    w[ok] = np.exp(-(errors[ok] - errors[ok].min()) * effective_points / (2.0 * noise_m**2))
    return w / w.sum()


class MapLocalizer:
    """Pose of one robot: an extended Kalman filter over ``(x, y, yaw, gyroscope bias)``.

    Call :meth:`reset` at a known pose and :meth:`predict` with the odometry of every step. Two matches against the
    drone's map correct the estimate now and then:

    * :meth:`correct` compares the last height scans with the elevation map. It needs bumps or edges.
    * :meth:`correct_objects` puts the range sensor's hits on standing things onto the drone's ``obstacles``, a mask
      of ``grid``. It also works on flat ground, but less precisely.

    Both score a grid of poses around the prediction and take the weighted mean as a measurement, with the spread of
    the weights as its covariance. A direction the scores say nothing about, such as along a wall, is left to the
    odometry. ``drift`` is what the filter assumes about the odometry; ``use_map=False`` turns both matches off.
    """

    def __init__(
        self,
        elevation: np.ndarray,
        grid: GridSpec,
        cfg: LocalizerCfg | None = None,
        drift: OdometryDriftCfg | None = None,
        *,
        use_map: bool = True,
        obstacles: np.ndarray | None = None,
    ):
        self.cfg = cfg or LocalizerCfg()
        self.drift = drift or OdometryDriftCfg()
        self.use_map = use_map
        self.elevation = _GridLookup(elevation, grid)
        self.obstacle_distance = _obstacle_distance(obstacles, grid) if use_map and obstacles is not None else None
        self.reset((0.0, 0.0, 0.0))

    def reset(self, pose: ArrayLike) -> None:
        """Start again at a known pose."""
        x, y, yaw = (float(v) for v in pose)
        c = self.cfg
        self.state = np.array([x, y, wrap_angle(yaw), 0.0])
        sigmas = [c.initial_sigma_xy_m, c.initial_sigma_xy_m, c.initial_sigma_yaw_rad, self.drift.yaw_rate_bias_sigma]
        self.covariance = np.diag([sigma**2 for sigma in sigmas])
        self.odometry = self.pose  # odometry alone, never corrected: places the scans relative to each other
        self.scans: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=c.scans)

    @property
    def pose(self) -> np.ndarray:
        """The estimate ``(x, y, yaw)``."""
        return self.state[:3].copy()

    def predict(self, vx: float, vy: float, wz: float, dt: float) -> None:
        """Move the estimate by one odometry sample: yaw-frame velocities [m/s] and yaw rate [rad/s] for ``dt`` [s]."""
        self.odometry = integrate_pose(self.odometry, vx, vy, wz, dt)
        x, y, yaw, bias = self.state
        w = wz - bias
        mid = yaw + 0.5 * w * dt
        c, s = math.cos(mid), math.sin(mid)
        dx = (c * vx - s * vy) * dt
        dy = (s * vx + c * vy) * dt
        self.state = np.array([x + dx, y + dy, wrap_angle(yaw + w * dt), bias])
        jac = np.eye(4)
        jac[0, 2], jac[1, 2] = -dy, dx
        jac[0, 3], jac[1, 3] = 0.5 * dt * dy, -0.5 * dt * dx
        jac[2, 3] = -dt
        d = self.drift
        walked = math.hypot(vx, vy) * dt
        q_xy = (d.velocity_noise_sigma * dt) ** 2 + d.speed_scale_sigma**2 * walked * self.cfg.scale_correlation_m
        q = np.diag([q_xy, q_xy, (d.yaw_rate_noise_sigma * dt) ** 2, self.cfg.bias_walk**2 * dt])
        self.covariance = jac @ self.covariance @ jac.T + q

    def add_scan(self, points_xy: np.ndarray, z: np.ndarray) -> None:
        """Keep a height scan for the next matches: points ``(K, 2)`` and heights ``(K,)`` [m], without misses."""
        if len(points_xy):
            keep = _pick_evenly(len(points_xy), self.cfg.points_per_scan)
            self.scans.append((self.odometry.copy(), points_xy[keep], z[keep]))

    def correct(self) -> MatchResult:
        """Match the kept height scans against the elevation map and pull the estimate towards the result."""
        c = self.cfg
        if not self.use_map or not self.scans:
            return MatchResult("no_scan")
        points, heights = self._patch()
        # On a plane of any slope every shift fits equally well, so there has to be relief besides it.
        relief, known = self._relief(points)
        if known < 1.0 - c.max_unknown_fraction:
            return MatchResult("unknown", relief_m=relief)
        if relief < c.min_relief_m:
            return MatchResult("flat", relief_m=relief)
        reason, measured, cov = self._search(
            lambda poses: self._height_errors(points, heights, poses), c, c.height_noise_m
        )
        if reason:
            return MatchResult(reason, relief_m=relief)
        shift, sigma = self._update(measured, cov)
        return MatchResult(shift=shift, sigma_m=sigma, relief_m=relief)

    def correct_objects(self, points_xy: np.ndarray, z: np.ndarray) -> MatchResult:
        """Match one scan of the range sensor, hits ``(K, 2)`` and heights ``(K,)`` [m] without misses, against the
        drone's obstacle cells and pull the estimate towards the result."""
        c = self.cfg.objects
        if self.obstacle_distance is None:
            return MatchResult("no_scan")
        # The hits on standing things that a pose of the window can bring close to an obstacle cell. The others cost
        # the same at every pose.
        x, y = (v[0] for v in _place(points_xy, self.state[None, :3]))
        in_range = np.hypot(points_xy[:, 0], points_xy[:, 1]) <= c.max_range_m
        standing = z - self.elevation(x, y) > c.min_height_m
        reachable = self.obstacle_distance(x, y) <= self._window()[0] + c.distance_cap_m
        points = points_xy[in_range & standing & reachable]
        if len(points) < c.min_points:
            return MatchResult("few", hits=len(points))
        points = points[_pick_evenly(len(points), c.max_points)]
        reason, measured, cov = self._search(lambda poses: self._object_errors(points, poses), c, c.hit_noise_m)
        if reason:
            return MatchResult(reason, hits=len(points))
        inliers = float(np.mean(self.obstacle_distance(*_place(points, measured[None, :])) <= c.inlier_m))
        if inliers < c.min_inlier_fraction:
            return MatchResult("mismatch", hits=len(points), inlier_fraction=inliers)
        shift, sigma = self._update(measured, cov)
        return MatchResult(shift=shift, sigma_m=sigma, hits=len(points), inlier_fraction=inliers)

    def _patch(self) -> tuple[np.ndarray, np.ndarray]:
        """All kept scans in the robot's present frame, placed by odometry: points ``(P, 2)`` and heights ``(P,)``."""
        ox, oy, oyaw = self.odometry
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        points, heights = [], []
        for (sx, sy, syaw), p, h in self.scans:
            cw, sw = math.cos(syaw), math.sin(syaw)
            wx = sx + cw * p[:, 0] - sw * p[:, 1] - ox
            wy = sy + sw * p[:, 0] + cw * p[:, 1] - oy
            points.append(np.column_stack([c * wx - s * wy, s * wx + c * wy]))
            heights.append(h)
        return np.concatenate(points), np.concatenate(heights)

    def _relief(self, points: np.ndarray) -> tuple[float, float]:
        """RMS height [m] of the map under the points around its best-fit plane, and the share of known points."""
        x, y = (v[0] for v in _place(points, self.state[None, :3]))
        h = self.elevation(x, y)
        ok = np.isfinite(h)
        if ok.sum() < 6:
            return 0.0, float(ok.mean())
        a = np.column_stack([np.ones(ok.sum()), x[ok] - x[ok].mean(), y[ok] - y[ok].mean()])
        coef, *_ = np.linalg.lstsq(a, h[ok], rcond=None)
        r = h[ok] - a @ coef
        return float(np.sqrt(np.mean(r * r))), float(ok.mean())

    def _height_errors(self, points: np.ndarray, heights: np.ndarray, poses: np.ndarray) -> np.ndarray:
        """Mean squared height difference per pose once its mean is removed; inf with too many unknown cells."""
        diff = heights[None, :] - self.elevation(*_place(points, poses))
        known = np.isfinite(diff)
        n = np.maximum(known.sum(axis=1), 1)
        d = np.where(known, diff, 0.0)
        e = np.where(known, d - (d.sum(axis=1) / n)[:, None], 0.0)
        mean_squared = np.minimum(e * e, self.cfg.residual_cap_m**2).sum(axis=1) / n
        return np.where(known.mean(axis=1) >= 1.0 - self.cfg.max_unknown_fraction, mean_squared, np.inf)

    def _object_errors(self, points: np.ndarray, poses: np.ndarray) -> np.ndarray:
        """Mean squared distance per pose from the hits to the nearest obstacle cell."""
        d = self.obstacle_distance(*_place(points, poses))
        return np.fmin(d * d, self.cfg.objects.distance_cap_m**2).mean(axis=1)  # off the map (NaN) costs the cap too

    def _window(self) -> tuple[float, float]:
        """Half-widths of the search window in x and y [m] and in yaw [rad]."""
        c = self.cfg
        p = self.covariance
        half_xy = float(np.clip(c.window_sigmas * math.sqrt(max(p[0, 0], p[1, 1])), *c.window_xy_m))
        half_yaw = float(np.clip(c.window_sigmas * math.sqrt(p[2, 2]), *c.window_yaw_rad))
        return half_xy, half_yaw

    def _search(
        self, errors: Callable[[np.ndarray], np.ndarray], cfg: LocalizerCfg | ObjectMatchCfg, noise_m: float
    ) -> tuple[str, np.ndarray | None, np.ndarray | None]:
        """Search the poses around the prediction, coarse and then fine.

        ``errors`` gives the mean squared error [m^2] of poses ``(C, 3)``, ``noise_m`` is the error of one point, and
        ``cfg`` holds the settings of the match. Returns ``("", pose, covariance)``, or the reason why there is no
        match (see :class:`MatchResult`) and None twice.
        """
        c = self.cfg
        prior = self.pose
        half_xy, half_yaw = self._window()
        window = np.array([half_xy, half_xy, half_yaw])
        steps = np.array([c.coarse_xy, c.coarse_xy, c.coarse_yaw])
        offsets = _pose_grid(steps, window)
        coarse = errors(prior + offsets)
        if not np.isfinite(coarse).any():
            return "unknown", None, None
        weights = _weights(coarse, cfg.effective_points, noise_m)
        # The weighted mean, not the best pose: between two poses that fit equally well it stays in the middle, with a
        # wide covariance, instead of jumping to one of them.
        mean = weights @ offsets
        if np.any(np.abs(mean / window) > 1.0 - 0.5 / steps):
            self.covariance[:3, :] *= 2.0  # the next window is twice as wide
            self.covariance[:, :3] *= 2.0
            return "edge", None, None
        cov = self._match_covariance(offsets, weights, window, steps)
        if cov is None:
            return "flat", None, None

        coarse_step = window / steps
        fine_steps = np.array([c.fine_xy, c.fine_xy, c.fine_yaw])
        fine_offsets = mean + _pose_grid(fine_steps, coarse_step)
        fine = errors(prior + fine_offsets)
        if not np.isfinite(fine).any():
            return "unknown", None, None
        measured = prior + _weights(fine, cfg.effective_points, noise_m) @ fine_offsets
        fine_step = coarse_step / fine_steps
        floor = np.array([cfg.min_sigma_xy_m, cfg.min_sigma_xy_m, cfg.min_sigma_yaw_rad])
        return "", measured, cov + np.diag(fine_step**2 / 12.0 + floor**2)

    def _match_covariance(
        self, offsets: np.ndarray, weights: np.ndarray, window: np.ndarray, steps: np.ndarray
    ) -> np.ndarray | None:
        """Covariance ``(3, 3)`` from the weights of the coarse grid, very wide in the directions they say nothing
        about; None when that is every direction."""
        u = offsets / window
        d = u - weights @ u
        cov = (weights[:, None] * d).T @ d
        # equal weights everywhere would spread like the grid itself
        flat = np.array([np.mean(np.square(np.linspace(-1.0, 1.0, 2 * n + 1))) for n in steps])
        values, vectors = np.linalg.eigh(cov)
        uninformative = values > self.cfg.flat_fraction * ((vectors**2).T @ flat)
        if uninformative.all():
            return None
        values = np.where(uninformative, 1e4, np.maximum(values, 0.0))
        return (vectors @ np.diag(values) @ vectors.T) * np.outer(window, window)

    def _update(self, measured: np.ndarray, cov: np.ndarray) -> tuple[tuple[float, float, float], float]:
        """Kalman update with a measured pose. Returns the shift of the pose, and the measurement's standard deviation
        in its best-known direction [m]."""
        h = np.eye(3, 4)
        innovation = measured - self.state[:3]
        innovation[2] = wrap_angle(innovation[2])
        p = self.covariance
        gain = p @ h.T @ np.linalg.inv(h @ p @ h.T + cov)
        delta = gain @ innovation
        self.state = self.state + delta
        self.state[2] = wrap_angle(self.state[2])
        i_kh = np.eye(4) - gain @ h
        self.covariance = i_kh @ p @ i_kh.T + gain @ cov @ gain.T
        sigma_m = math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).min(), 0.0))
        return (float(delta[0]), float(delta[1]), float(delta[2])), sigma_m
