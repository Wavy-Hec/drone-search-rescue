"""Where is the robot? Odometry with drift, corrected by matching what the robot senses against the drone's map.

The path follower steers by the robot's pose. In the simulator that pose is exact; a robot in the field only knows
how its legs and its gyroscope say it moved (odometry), and that drifts: speeds that read a few percent off, a
gyroscope with a small bias. This module estimates the pose the way a robot without GPS would:

* :class:`DriftingOdometry`: the drift model. The true body velocities with a speed scale error and a yaw-rate
  bias fixed per robot, plus white noise on every sample (:class:`OdometryDriftCfg`).
* :class:`MapLocalizer`: an extended Kalman filter over ``(x, y, yaw, yaw-rate bias)``. Odometry predicts; two
  matches against the drone's map correct it, each a measurement of the pose with a covariance of its own, so either
  one corrects the pose where it has something to say:

  - the **height match** (:meth:`~MapLocalizer.correct`): the last few height scans (a patch of terrain around the
    robot, the scans placed relative to each other by odometry) against the drone's elevation map. A pose is scored
    by how well the patch's heights fit the map's: the mean squared difference once their mean is removed, each
    squared difference capped, so a few cells where the map is wrong cannot pull the match.
  - the **object match** (:meth:`~MapLocalizer.correct_objects`, given the drone's obstacle cells): one scan of the
    range sensor against the cells where the drone's camera saw something standing on the terrain (the surface
    map's, :func:`~drone_lab.teaming.inputs.surface_obstacles`). Only the hits on what stands on the ground count:
    more than :attr:`ObjectMatchCfg.min_height_m` above the elevation map where the prediction puts them (a cone, a
    crate, a person, a tree trunk, the wall of a raised block). It is a likelihood field: a pose is scored by the mean
    squared distance of its hits to the nearest obstacle cell (a distance transform of the cells; a hit anywhere in
    one is on it), each distance capped, so a hit on something the drone did not map costs the same at every pose.

  Both are correlative searches: every pose of a grid of ``(dx, dy, dyaw)`` around the prediction is scored, the
  scores weigh the poses like likelihoods, and the match is their weighted mean, first on a coarse grid over a window
  of a few standard deviations of the prediction, then on a finer one around the coarse result; the spread of the
  weights over the coarse grid is the match's covariance, which sets how far the filter follows it. (The weighted
  mean, not the best pose: two poses that fit equally well leave the match between them, with a wide covariance,
  instead of a confident jump to either.)

A match is applied only where it has something to say. Height matching sees shape only. On flat ground, and on a
plane of any slope, every shift fits as well as any other (a shift along a slope changes all heights by the same
amount, which the free mean takes up), so before the search the height match measures the patch's relief once a
best-fit plane is removed and is skipped below :attr:`LocalizerCfg.min_relief_m`, or when too much of the patch lies
on cells the map does not know. The object match is skipped with fewer than :attr:`ObjectMatchCfg.min_points` hits
near the drone's obstacle cells, and after the search, at the pose it found, most of the hits must lie on those cells
(:attr:`ObjectMatchCfg.min_inlier_fraction`): where the robot sees things the drone did not map, or not where it
mapped them, the match is not trusted. For both, a direction along which the weights spread like those of a flat
landscape carries no information and is left to odometry (a straight edge or wall fixes the pose across it, not along
it), and a match that lands on the edge of the window is not trusted either: the window grows for the next one.
Edges, bumps and the crater's rim are what the height match locks on to; on the flat border around the site, where
it has nothing, the object match locks on to the cones around the landing pad, the people and the walls of the
raised ground. The drone's obstacle cells cover a little more than the objects, so an object match is good to about
:attr:`ObjectMatchCfg.min_sigma_xy_m`, and where both matches apply the sharper height match weighs more.

Frames: world ``(x, y)`` [m] and yaw [rad] (counter-clockwise from +x); the points of a scan are given in the
robot's yaw-aligned frame (x forward, y left, no tilt) and their heights in one fixed vertical frame, the elevation
map's (in the simulator the world's: over the few seconds of a patch, the robot's vertical motion is assumed known
from odometry, and the object match also takes the robot's height over the map as known). numpy and scipy (the
distance transform).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from drone_lab.mapping import GridSpec

__all__ = [
    "DriftingOdometry",
    "LocalizerCfg",
    "MapLocalizer",
    "MatchResult",
    "ObjectMatchCfg",
    "OdometryDriftCfg",
    "integrate_pose",
    "wrap_angle",
]


def wrap_angle(a: ArrayLike) -> np.ndarray | float:
    """Angle(s) wrapped to [-pi, pi) [rad]."""
    out = (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    return float(out) if out.ndim == 0 else out


def integrate_pose(pose: ArrayLike, vx: float, vy: float, wz: float, dt: float) -> np.ndarray:
    """The pose ``(x, y, yaw)`` after moving for ``dt`` [s] with the yaw-frame velocities ``(vx, vy)`` [m/s] and the
    yaw rate ``wz`` [rad/s] (midpoint rule)."""
    x, y, yaw = (float(v) for v in np.asarray(pose, dtype=float).ravel()[:3])
    mid = yaw + 0.5 * wz * dt
    c, s = math.cos(mid), math.sin(mid)
    return np.array([x + (c * vx - s * vy) * dt, y + (s * vx + c * vy) * dt, wrap_angle(yaw + wz * dt)])


# ---------------------------------------------------------------------------------------------- odometry
@dataclass(frozen=True)
class OdometryDriftCfg:
    """How a robot's odometry drifts. Scale and bias are drawn once per robot; the noise on every sample."""

    speed_scale_sigma: float = 0.03
    """Standard deviation of the speed scale error (0.03: the speeds of a robot read about 3 % high or low)."""

    yaw_rate_bias_sigma: float = 0.003
    """Standard deviation of the gyroscope bias [rad/s] (0.003 rad/s: about 0.2 degrees per second, what is left of
    a consumer-grade gyroscope's bias after a calibration at rest)."""

    velocity_noise_sigma: float = 0.05
    """White noise on every velocity sample [m/s]."""

    yaw_rate_noise_sigma: float = 0.02
    """White noise on every yaw-rate sample [rad/s]."""

    def scaled(self, factor: float) -> OdometryDriftCfg:
        """Every standard deviation times ``factor`` (0: perfect odometry)."""
        f = float(factor)
        return replace(
            self,
            speed_scale_sigma=f * self.speed_scale_sigma,
            yaw_rate_bias_sigma=f * self.yaw_rate_bias_sigma,
            velocity_noise_sigma=f * self.velocity_noise_sigma,
            yaw_rate_noise_sigma=f * self.yaw_rate_noise_sigma,
        )

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


class DriftingOdometry:
    """What one robot's odometry reads, given its true velocities (see :class:`OdometryDriftCfg`)."""

    def __init__(self, cfg: OdometryDriftCfg | None = None, rng: np.random.Generator | None = None):
        self.cfg = cfg or OdometryDriftCfg()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.scale = 1.0 + self.rng.normal(0.0, self.cfg.speed_scale_sigma, size=2)
        """Speed scale of ``(vx, vy)``, fixed for this robot."""
        self.bias = float(self.rng.normal(0.0, self.cfg.yaw_rate_bias_sigma))
        """Gyroscope bias [rad/s], fixed for this robot."""

    def measure(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        """The odometry's ``(vx, vy, yaw rate)`` for the true yaw-frame velocities [m/s] and yaw rate [rad/s]."""
        c = self.cfg
        n = self.rng.normal(0.0, 1.0, size=3)
        return (
            float(self.scale[0] * vx + c.velocity_noise_sigma * n[0]),
            float(self.scale[1] * vy + c.velocity_noise_sigma * n[1]),
            float(wz + self.bias + c.yaw_rate_noise_sigma * n[2]),
        )


# ---------------------------------------------------------------------------------------------- localizer
@dataclass(frozen=True)
class ObjectMatchCfg:
    """Settings of the object match of :class:`MapLocalizer` (:meth:`~MapLocalizer.correct_objects`). The search
    window and its grids are the height match's (:class:`LocalizerCfg`)."""

    min_height_m: float = 0.2
    """A hit counts when it lies more than this above the drone's elevation map where the prediction puts it [m]:
    the obstacle test of the surface map and of the robot's own map (``--obstacle_height``)."""
    max_range_m: float = 8.0
    """Only hits this close to the robot, horizontally, are matched [m]."""
    max_points: int = 200
    """Hits kept of a scan (spread over it)."""
    min_points: int = 20
    """Least number of hits near the drone's obstacle cells (close enough to one that a pose of the search window can
    bring them within :attr:`distance_cap_m` of it) for a match; with fewer the odometry is kept."""
    distance_cap_m: float = 0.5
    """Distances to the nearest obstacle cell are capped at this [m]."""
    hit_noise_m: float = 0.1
    """How far from the drone's obstacle cells a hit may lie at the true pose [m] (sets how sharply the scores single
    out a pose)."""
    effective_points: float = 20.0
    """How many independent hits a scan counts as: the hits on one object share that object's error on the map, so
    the score of a pose counts this many, not all of them."""
    inlier_m: float = 0.1
    """A hit within this of an obstacle cell is explained by the drone's map [m] (at the true pose nearly every hit is:
    the cells cover the objects)."""
    min_inlier_fraction: float = 0.6
    """Least share of the hits the drone's map explains at the matched pose; below, the match is not trusted."""
    min_sigma_xy_m: float = 0.2
    """Least standard deviation of a match in x and y [m]. The drone's obstacle cells cover more than the object (a
    whole cell where it reaches into one, and the camera's view of its sides), and the hits on the side the robot sees
    may slide into that margin, so a match is good to about this much, however sharp its scores (the height match's
    floor, :attr:`LocalizerCfg.min_sigma_xy_m`, is far lower: where it has relief, it weighs more)."""
    min_sigma_yaw_rad: float = math.radians(1.0)
    """Least standard deviation of a match in yaw [rad] (that margin seen from a few metres)."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass(frozen=True)
class LocalizerCfg:
    """Settings of :class:`MapLocalizer`."""

    initial_sigma_xy_m: float = 0.05
    """Uncertainty of the start pose (the robot is put down on a known spot, the landing pad) [m]."""
    initial_sigma_yaw_rad: float = 0.01
    """[rad]."""
    bias_walk: float = 1e-4
    """How fast the filter lets the gyroscope bias wander [rad/s per sqrt(s)]."""
    scale_correlation_m: float = 10.0
    """A speed scale error moves the pose along the path in step with the distance walked; the filter grows its
    uncertainty as if the error stayed the same over this many metres [m]."""
    scans: int = 5
    """Height scans per matched patch (the latest and the ones before it)."""
    points_per_scan: int = 40
    """Points kept of every scan (spread over it)."""
    min_relief_m: float = 0.02
    """Least RMS height of the patch on the map around its best-fit plane for a match [m]: below, the ground is too
    flat (or too plane) to say anything."""
    max_unknown_fraction: float = 0.3
    """Largest share of the patch that may lie on unknown map cells."""
    window_sigmas: float = 3.0
    """Half-width of the search window in standard deviations of the predicted pose."""
    window_xy_m: tuple[float, float] = (0.3, 1.5)
    """Least and largest half-width of the window in x and y [m]."""
    window_yaw_rad: tuple[float, float] = (math.radians(1.5), math.radians(6.0))
    """Least and largest half-width of the window in yaw [rad]."""
    coarse_xy: int = 4
    """Coarse grid: ``2 n + 1`` positions per axis in x and y."""
    coarse_yaw: int = 2
    """Coarse grid: ``2 n + 1`` headings."""
    fine_xy: int = 2
    """Fine grid around the coarse result, one coarse step to each side: ``2 n + 1`` positions per axis."""
    fine_yaw: int = 2
    """Fine grid: ``2 n + 1`` headings."""
    residual_cap_m: float = 0.2
    """Squared height differences are capped at this difference squared [m]."""
    height_noise_m: float = 0.04
    """Height error of a matched point on the map [m] (sets how sharply the scores single out a pose)."""
    effective_points: float = 25.0
    """How many independent points a patch counts as: its points are not independent (neighbouring scans overlap,
    map errors are smooth), so the score of a pose counts this many, not all of them."""
    flat_fraction: float = 0.5
    """A direction of the search window is left to odometry when the scores spread along it like this fraction of
    a flat landscape (one that does not prefer any pose)."""
    min_sigma_xy_m: float = 0.03
    """Least standard deviation of a match in x and y [m]."""
    min_sigma_yaw_rad: float = math.radians(0.5)
    """Least standard deviation of a match in yaw [rad]."""
    objects: ObjectMatchCfg = field(default_factory=ObjectMatchCfg)
    """The object match (used when the localizer is given the drone's obstacle cells)."""

    def to_dict(self) -> dict:
        """Settings as plain JSON types."""
        return asdict(self)


@dataclass
class MatchResult:
    """What one match (:meth:`MapLocalizer.correct` or :meth:`MapLocalizer.correct_objects`) did."""

    applied: bool
    reason: str = ""
    """Why the odometry was kept (empty when the match was applied): ``no_scan`` (nothing to match), ``unknown`` (too
    much of the patch off the known map), ``flat`` (no relief, or no direction with information), ``edge`` (the match
    on the edge of the search window); for the object match also ``few`` (too few hits near the drone's obstacle
    cells) and ``mismatch`` (at the matched pose too few of them on those cells)."""
    relief_m: float = math.nan
    """RMS height of the patch on the map around its best-fit plane [m] (height match)."""
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Correction applied to the pose ``(dx [m], dy [m], dyaw [rad])``."""
    sigma_m: float = math.nan
    """Standard deviation of the match along its best-known direction in x and y [m]."""
    window_m: float = math.nan
    """Half-width of the search window in x and y [m]."""
    hits: int = 0
    """Hits the object match used: on what stands on the ground, near the drone's obstacle cells (at most
    :attr:`ObjectMatchCfg.max_points`)."""
    inlier_fraction: float = math.nan
    """Share of those hits on the drone's obstacle cells at the matched pose (object match)."""


class _GridLookup:
    """Bilinear values of a grid map (heights, distances) at world points of any shape; NaN where a corner is unknown
    or off the map."""

    def __init__(self, z: np.ndarray, grid: GridSpec):
        self.grid = grid
        self.z = np.pad(np.asarray(z, dtype=float), 1, constant_values=np.nan)  # one ring of unknown around the map

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = self.grid
        fx = (np.asarray(x, dtype=float) - g.x_min) / g.resolution - 0.5
        fy = (np.asarray(y, dtype=float) - g.y_min) / g.resolution - 0.5
        x0 = np.floor(fx)
        y0 = np.floor(fy)
        tx = fx - x0
        ty = fy - y0
        # corner indices in the padded map; everything off the map lands on the unknown ring
        ix = np.clip(x0.astype(np.int64) + 1, 0, g.nx)
        iy = np.clip(y0.astype(np.int64) + 1, 0, g.ny)
        z = self.z
        top = (1.0 - tx) * z[iy, ix] + tx * z[iy, ix + 1]
        bottom = (1.0 - tx) * z[iy + 1, ix] + tx * z[iy + 1, ix + 1]
        return (1.0 - ty) * top + ty * bottom


def _grid_offsets(n: int, half: float) -> np.ndarray:
    return np.linspace(-half, half, 2 * n + 1) if n > 0 else np.zeros(1)


class MapLocalizer:
    """Pose of one robot from odometry, height-scan matching and, given the drone's obstacle cells, object matching
    (see the module docstring).

    Use: :meth:`reset` at a known pose, then every policy step :meth:`predict` with the odometry; now and then
    :meth:`add_scan` and :meth:`correct`, and :meth:`correct_objects` with a scan of the range sensor. :attr:`pose`
    is the estimate.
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
        """
        Args:
            elevation: The drone's elevation map the scans are matched against [m] (NaN = unknown).
            grid: Its grid.
            cfg: Settings (default: :class:`LocalizerCfg`).
            drift: What the filter assumes about the odometry's drift (default: :class:`OdometryDriftCfg`).
            use_map: False: odometry alone (:meth:`correct` and :meth:`correct_objects` never change the pose).
            obstacles: The drone's obstacle cells, a boolean mask of ``grid`` (the surface map's), for the object
                match; None: no object match.
        """
        self.cfg = cfg or LocalizerCfg()
        self.drift = drift or OdometryDriftCfg()
        self.use_map = bool(use_map)
        self.lookup = _GridLookup(elevation, grid)
        self.obstacle_distance: _GridLookup | None = None
        """Distance from each cell to the nearest obstacle cell [m] at world points (NaN everywhere without obstacle
        cells); None: no object match."""
        if self.use_map and obstacles is not None:
            mask = np.asarray(obstacles)
            if mask.dtype != bool or mask.shape != grid.shape:
                raise ValueError(
                    f"obstacles must be a boolean mask of the grid's shape {grid.shape}, got {mask.dtype} {mask.shape}"
                )
            if mask.any():
                # from each cell centre to the nearest obstacle cell's edge: a hit anywhere in a marked cell is on it
                distance = np.maximum(ndimage.distance_transform_edt(~mask) - 0.5, 0.0) * grid.resolution
            else:
                distance = np.full(grid.shape, np.nan)  # nothing is near an obstacle cell
            self.obstacle_distance = _GridLookup(distance, grid)
        self.reset((0.0, 0.0, 0.0))

    # ------------------------------------------------------------------------------------------------ state
    def reset(self, pose: ArrayLike) -> None:
        """Start again at the known pose ``(x, y, yaw)``: forget the scans, keep nothing of the old estimate."""
        x, y, yaw = (float(v) for v in np.asarray(pose, dtype=float).ravel()[:3])
        c = self.cfg
        self.state = np.array([x, y, wrap_angle(yaw), 0.0])
        """``(x [m], y [m], yaw [rad], gyroscope bias [rad/s])``."""
        self.covariance = np.diag(
            [
                c.initial_sigma_xy_m**2,
                c.initial_sigma_xy_m**2,
                c.initial_sigma_yaw_rad**2,
                self.drift.yaw_rate_bias_sigma**2,
            ]
        )
        self.odometry = np.array([x, y, wrap_angle(yaw)])
        """Dead-reckoned pose (odometry alone, never corrected): places the scans of a patch relative to each other."""
        self.scans: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=max(1, int(c.scans)))

    @property
    def pose(self) -> np.ndarray:
        """Estimated ``(x [m], y [m], yaw [rad])``."""
        return self.state[:3].copy()

    @property
    def sigma_xy_m(self) -> float:
        """Standard deviation of the estimate along its least-known direction in x and y [m]."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.covariance[:2, :2]).max(), 0.0)))

    # -------------------------------------------------------------------------------------------- odometry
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

    # ------------------------------------------------------------------------------------- height matching
    def add_scan(self, points_xy: ArrayLike, z: ArrayLike) -> None:
        """Keep a height scan for the next matches: points ``(K, 2)`` in the robot's yaw-aligned frame [m] and their
        heights ``(K,)`` [m] (misses as non-finite values are dropped; at most
        :attr:`LocalizerCfg.points_per_scan` points, spread over the scan, are kept)."""
        p = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        h = np.asarray(z, dtype=float).ravel()
        ok = np.all(np.isfinite(p), axis=1) & np.isfinite(h)
        p, h = p[ok], h[ok]
        n = int(self.cfg.points_per_scan)
        if len(p) > n:
            keep = np.round(np.linspace(0, len(p) - 1, n)).astype(int)
            p, h = p[keep], h[keep]
        if len(p):
            self.scans.append((self.odometry.copy(), p, h))

    def _patch(self) -> tuple[np.ndarray, np.ndarray]:
        """The kept scans in the robot's frame now (placed by odometry): points ``(P, 2)`` and heights ``(P,)``."""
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

    def _place(self, points: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World coordinates of the patch for every pose ``(C, 3)``: arrays ``(C, P)``."""
        c = np.cos(poses[:, 2])[:, None]
        s = np.sin(poses[:, 2])[:, None]
        wx = poses[:, 0, None] + c * points[:, 0] - s * points[:, 1]
        wy = poses[:, 1, None] + s * points[:, 0] + c * points[:, 1]
        return wx, wy

    def _scores(self, points: np.ndarray, heights: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(mean capped squared height difference (C,), share of the patch on known cells (C,))`` per pose."""
        wx, wy = self._place(points, poses)
        diff = heights[None, :] - self.lookup(wx, wy)
        known = np.isfinite(diff)
        n = np.maximum(known.sum(axis=1), 1)
        d = np.where(known, diff, 0.0)
        e = np.where(known, d - (d.sum(axis=1) / n)[:, None], 0.0)
        cap = self.cfg.residual_cap_m**2
        return np.minimum(e * e, cap).sum(axis=1) / n, known.mean(axis=1)

    def _relief(self, points: np.ndarray, pose: np.ndarray) -> tuple[float, float]:
        """``(RMS of the map's heights under the patch around their best-fit plane [m], known share)`` at ``pose``."""
        wx, wy = self._place(points, pose[None, :])
        h = self.lookup(wx[0], wy[0])
        ok = np.isfinite(h)
        if ok.sum() < 6:
            return 0.0, float(ok.mean())
        a = np.column_stack([np.ones(ok.sum()), wx[0, ok] - wx[0, ok].mean(), wy[0, ok] - wy[0, ok].mean()])
        coef, *_ = np.linalg.lstsq(a, h[ok], rcond=None)
        r = h[ok] - a @ coef
        return float(np.sqrt(np.mean(r * r))), float(ok.mean())

    def correct(self) -> MatchResult:
        """Match the kept scans against the map around the predicted pose and, if the match says something, pull
        the estimate towards it (Kalman update)."""
        c = self.cfg
        if not self.use_map or not self.scans:
            return MatchResult(False, "no_scan")
        points, heights = self._patch()
        prior = self.state[:3].copy()
        relief, known = self._relief(points, prior)
        if known < 1.0 - c.max_unknown_fraction:
            return MatchResult(False, "unknown", relief_m=relief)
        if relief < c.min_relief_m:
            return MatchResult(False, "flat", relief_m=relief)

        def score(poses: np.ndarray) -> np.ndarray:
            mean_squared, share = self._scores(points, heights, poses)
            return np.where(share >= 1.0 - c.max_unknown_fraction, mean_squared, np.inf)

        half_xy, _ = self._window()
        floor = np.array([c.min_sigma_xy_m, c.min_sigma_xy_m, c.min_sigma_yaw_rad])
        reason, measured, cov = self._search(score, c.effective_points, c.height_noise_m, floor)
        if reason:
            return MatchResult(False, reason, relief_m=relief, window_m=half_xy)
        shift = self._update(measured, cov)
        sigma = float(math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).min(), 0.0)))
        return MatchResult(True, "", relief_m=relief, shift=shift, sigma_m=sigma, window_m=half_xy)

    # ------------------------------------------------------------------------------------- object matching
    def correct_objects(self, points_xy: ArrayLike, z: ArrayLike) -> MatchResult:
        """Match one scan of the range sensor against the drone's obstacle cells around the predicted pose and, if the
        match says something, pull the estimate towards it (Kalman update).

        Args:
            points_xy: The hits ``(K, 2)`` in the robot's yaw-aligned frame [m]; misses (non-finite values) and hits
                farther than :attr:`ObjectMatchCfg.max_range_m` are dropped.
            z: Their heights ``(K,)`` [m], in the vertical frame of the elevation map.
        """
        c = self.cfg.objects
        if self.obstacle_distance is None:
            return MatchResult(False, "no_scan")
        p = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        h = np.asarray(z, dtype=float).ravel()
        ok = np.all(np.isfinite(p), axis=1) & np.isfinite(h) & (np.hypot(p[:, 0], p[:, 1]) <= c.max_range_m)
        p, h = p[ok], h[ok]
        half_xy, _ = self._window()
        # the hits on what stands on the ground where the prediction puts them, close enough to an obstacle cell that
        # a pose of the window can explain them (the others cost the same at every pose)
        wx, wy = self._place(p, self.state[None, :3])
        standing = h - self.lookup(wx[0], wy[0]) > c.min_height_m
        points = p[standing & (self.obstacle_distance(wx[0], wy[0]) <= half_xy + c.distance_cap_m)]
        if len(points) < c.min_points:
            return MatchResult(False, "few", window_m=half_xy, hits=len(points))
        if len(points) > c.max_points:
            points = points[np.round(np.linspace(0, len(points) - 1, int(c.max_points))).astype(int)]
        cap = c.distance_cap_m**2

        def score(poses: np.ndarray) -> np.ndarray:
            d = self.obstacle_distance(*self._place(points, poses))
            return np.fmin(d * d, cap).mean(axis=1)  # off the map (NaN) costs the cap too

        floor = np.array([c.min_sigma_xy_m, c.min_sigma_xy_m, c.min_sigma_yaw_rad])
        reason, measured, cov = self._search(score, c.effective_points, c.hit_noise_m, floor)
        if reason:
            return MatchResult(False, reason, window_m=half_xy, hits=len(points))
        # where the drone's map does not explain what the robot sees, the best pose is no measurement of it
        inliers = float(np.mean(self.obstacle_distance(*self._place(points, measured[None, :])) <= c.inlier_m))
        if inliers < c.min_inlier_fraction:
            return MatchResult(False, "mismatch", window_m=half_xy, hits=len(points), inlier_fraction=inliers)
        shift = self._update(measured, cov)
        sigma = float(math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]).min(), 0.0)))
        return MatchResult(
            True, "", shift=shift, sigma_m=sigma, window_m=half_xy, hits=len(points), inlier_fraction=inliers
        )

    # --------------------------------------------------------------------------------------------- search
    def _window(self) -> tuple[float, float]:
        """Half-widths of the search window ``(x and y [m], yaw [rad])``: a few standard deviations of the predicted
        pose, within the limits."""
        c = self.cfg
        p = self.covariance
        half_xy = float(np.clip(c.window_sigmas * math.sqrt(max(p[0, 0], p[1, 1])), *c.window_xy_m))
        half_yaw = float(np.clip(c.window_sigmas * math.sqrt(p[2, 2]), *c.window_yaw_rad))
        return half_xy, half_yaw

    def _search(
        self,
        score: Callable[[np.ndarray], np.ndarray],
        effective_points: float,
        noise_m: float,
        floor: np.ndarray,
    ) -> tuple[str, np.ndarray | None, np.ndarray | None]:
        """The correlative search of both matches around the predicted pose (see the module docstring).

        Args:
            score: Scores of poses ``(C, 3)`` [m, m, rad]: ``(C,)``, a mean squared error [m^2] (lower is better; inf
                where a pose cannot be scored).
            effective_points: How many independent points a score counts as.
            noise_m: The error of one point [m].
            floor: Least standard deviation of the match ``(x [m], y [m], yaw [rad])``.

        Returns:
            ``(reason, measured pose (3,), its covariance (3, 3))``: an empty reason with the match, else why there is
            none (``unknown``: no pose could be scored; ``edge``: the match on the edge of the window, which grows for
            the next one; ``flat``: no direction with information) and None, None.
        """
        c = self.cfg
        prior = self.state[:3].copy()
        # coarse search over a window of a few standard deviations of the prediction
        half_xy, half_yaw = self._window()
        scale = np.array([half_xy, half_xy, half_yaw])
        steps = np.array([c.coarse_xy, c.coarse_xy, c.coarse_yaw])
        offsets = self._grid(steps, scale)
        coarse = score(prior + offsets)
        if not np.isfinite(coarse).any():
            return "unknown", None, None
        weights = self._weights(coarse, effective_points, noise_m)
        # where the scores put the pose: their weighted mean (along a flat direction that is the middle of the
        # window, and between two equally good poses it stays between them instead of picking one)
        mean = weights @ offsets
        edge = 1.0 - 0.5 / np.maximum(steps, 1)
        if np.any((steps > 0) & (np.abs(mean / scale) > edge)):
            self._widen()
            return "edge", None, None
        cov = self._landscape_covariance(offsets, weights, scale, steps)
        if cov is None:
            return "flat", None, None

        # finer search around it, one coarse step to each side
        coarse_step = scale / np.maximum(steps, 1)
        fine_steps = np.array([c.fine_xy, c.fine_xy, c.fine_yaw])
        fine = mean + self._grid(fine_steps, coarse_step)
        fine_score = score(prior + fine)
        if not np.isfinite(fine_score).any():
            return "unknown", None, None
        measured = prior + self._weights(fine_score, effective_points, noise_m) @ fine
        fine_step = coarse_step / np.maximum(fine_steps, 1)
        return "", measured, cov + np.diag(fine_step**2 / 12.0 + floor**2)

    @staticmethod
    def _grid(steps: np.ndarray, half: np.ndarray) -> np.ndarray:
        """Offsets ``(C, 3)`` of a search grid: ``2 n + 1`` values from ``-half`` to ``half`` per axis."""
        axes = [_grid_offsets(int(n), float(h)) for n, h in zip(steps, half, strict=True)]
        g = np.meshgrid(*axes, indexing="ij")
        return np.column_stack([a.ravel() for a in g])

    @staticmethod
    def _weights(score: np.ndarray, effective_points: float, noise_m: float) -> np.ndarray:
        """How likely each pose of a search grid is, from its score (normalized; 0 where the score is inf): the
        score is the mean squared error of ``effective_points`` independent points with the error ``noise_m`` [m]."""
        ok = np.isfinite(score)
        w = np.zeros_like(score)
        w[ok] = np.exp(-(score[ok] - score[ok].min()) * effective_points / (2.0 * noise_m**2))
        return w / w.sum()

    def _landscape_covariance(
        self, offsets: np.ndarray, weights: np.ndarray, scale: np.ndarray, steps: np.ndarray
    ) -> np.ndarray | None:
        """Covariance of the pose ``(3, 3)`` from the weights of the coarse grid, with the directions in which the
        scores are flat made uninformative; None when every direction is flat."""
        u = offsets / scale  # the window is [-1, 1] on every axis
        d = u - weights @ u
        cov = (weights[:, None] * d).T @ d
        # a flat landscape spreads along each axis like the grid positions do
        flat = np.array([np.mean(np.square(_grid_offsets(int(n), 1.0))) for n in steps])
        values, vectors = np.linalg.eigh(cov)
        uninformative = values > self.cfg.flat_fraction * ((vectors**2).T @ flat)
        if uninformative.all():
            return None
        values = np.where(uninformative, 1e4, np.maximum(values, 0.0))
        return (vectors @ np.diag(values) @ vectors.T) * np.outer(scale, scale)

    def _widen(self) -> None:
        """After a best pose on the edge of the window: let the next window be twice as wide."""
        self.covariance[:3, :] *= 2.0
        self.covariance[:, :3] *= 2.0

    def _update(self, measured: np.ndarray, cov: np.ndarray) -> tuple[float, float, float]:
        """Kalman update with the measured pose ``(x, y, yaw)`` and its covariance; returns the applied shift."""
        h = np.zeros((3, 4))
        h[0, 0] = h[1, 1] = h[2, 2] = 1.0
        innovation = measured - self.state[:3]
        innovation[2] = wrap_angle(innovation[2])
        p = self.covariance
        s = h @ p @ h.T + cov
        gain = p @ h.T @ np.linalg.inv(s)
        delta = gain @ innovation
        self.state = self.state + delta
        self.state[2] = wrap_angle(self.state[2])
        i_kh = np.eye(4) - gain @ h
        self.covariance = i_kh @ p @ i_kh.T + gain @ cov @ gain.T
        return float(delta[0]), float(delta[1]), float(delta[2])
