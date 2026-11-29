"""The pose estimate: odometry with drift, corrected by matching the height scan against the drone's map.

* the drift model (scale and bias per robot, noise per sample; none when scaled to 0) and the filter's prediction
  (odometry integrated exactly when there is no drift);
* one match on bumpy ground pulls a wrong pose back to the truth; flat ground and an unknown map keep the odometry;
  a straight ledge fixes the pose across it and leaves it alone along it; a pose outside the search window is not
  trusted, and the window grows;
* closed loop on synthetic terrain with a known truth: a robot walks a 22 m curve under the path follower, steering
  by its estimate; with the map the error stays bounded, odometry alone drifts, and on flat ground the matches are
  all skipped (the estimate is the odometry).

numpy only (``python tests/test_teaming_localization.py`` or under pytest).
"""

from __future__ import annotations

import math

import numpy as np
from _runner import main_for
from _world import Walker, World, bumps, flat


def _grid():
    from drone_lab.mapping import GridSpec

    return GridSpec(-2.0, -6.0, 0.25, 104, 48)  # 26 m x 12 m


def _localizer(terrain, pose, **cfg):
    from drone_lab.teaming.localization import LocalizerCfg, MapLocalizer, OdometryDriftCfg

    grid = _grid()
    world = World(terrain)
    loc = MapLocalizer(world.drone_map(grid), grid, LocalizerCfg(**cfg), OdometryDriftCfg())
    loc.reset(pose)
    return loc, world


def test_drift_model():
    from drone_lab.teaming.localization import DriftingOdometry, OdometryDriftCfg

    perfect = DriftingOdometry(OdometryDriftCfg().scaled(0.0), np.random.default_rng(1))
    assert perfect.measure(0.5, -0.1, 0.3) == (0.5, -0.1, 0.3)
    cfg = OdometryDriftCfg(
        speed_scale_sigma=0.05, yaw_rate_bias_sigma=0.02, velocity_noise_sigma=0.0, yaw_rate_noise_sigma=0.0
    )
    odo = DriftingOdometry(cfg, np.random.default_rng(2))
    vx, vy, wz = odo.measure(1.0, 0.5, 0.0)
    assert np.isclose(vx, odo.scale[0]) and np.isclose(vy, 0.5 * odo.scale[1]) and np.isclose(wz, odo.bias)
    assert odo.measure(1.0, 0.5, 0.0) == (vx, vy, wz)  # the scale and the bias stay with the robot
    assert odo.scale[0] != 1.0 and odo.bias != 0.0
    # many robots: scale errors and biases spread as configured
    robots = [DriftingOdometry(cfg, np.random.default_rng(s)) for s in range(400)]
    assert abs(np.std([r.bias for r in robots]) - 0.02) < 0.004
    assert abs(np.std([r.scale[0] for r in robots]) - 0.05) < 0.01
    noisy = DriftingOdometry(OdometryDriftCfg().scaled(2.0), np.random.default_rng(3))
    assert noisy.cfg.yaw_rate_noise_sigma == 2 * OdometryDriftCfg().yaw_rate_noise_sigma


def test_prediction_integrates_odometry():
    from drone_lab.teaming.localization import integrate_pose, wrap_angle

    loc, _ = _localizer(flat, (1.0, 2.0, 0.3))
    pose = np.array([1.0, 2.0, 0.3])
    sigma0 = loc.sigma_xy_m
    for k in range(500):  # a curve with some sideways motion
        vx, vy, wz = 0.6, 0.1 * math.sin(0.01 * k), 0.4 * math.cos(0.02 * k)
        loc.predict(vx, vy, wz, 0.02)
        pose = integrate_pose(pose, vx, vy, wz, 0.02)
    assert np.allclose(loc.pose[:2], pose[:2], atol=1e-9) and abs(wrap_angle(loc.pose[2] - pose[2])) < 1e-9
    assert np.allclose(loc.odometry, pose, atol=1e-9)
    assert loc.sigma_xy_m > sigma0  # the uncertainty grows with the distance walked
    # a straight line by hand
    assert np.allclose(integrate_pose((0, 0, 0), 1.0, 0.0, 0.0, 2.0), (2.0, 0.0, 0.0))
    assert np.allclose(integrate_pose((0, 0, math.pi / 2), 1.0, 0.5, 0.0, 1.0), (-0.5, 1.0, math.pi / 2))
    assert np.isclose(wrap_angle(3 * math.pi), -math.pi) and np.allclose(wrap_angle([0.0, 2 * math.pi]), [0.0, 0.0])


def _scans_along(loc, world, xy, yaw, n=5, step=0.3):
    """Scans every ``step`` metres on the way to the true pose ``(xy, yaw)``, the robot walking straight; the
    odometry is perfect over the patch (each scan's pose relative to the last is exact)."""
    c, s = math.cos(yaw), math.sin(yaw)
    for k in range(n - 1, -1, -1):
        p = np.asarray(xy) - k * step * np.array([c, s])
        scan = world.height_scan(p, yaw)
        local = np.column_stack(
            [c * (scan[:, 0] - p[0]) + s * (scan[:, 1] - p[1]), -s * (scan[:, 0] - p[0]) + c * (scan[:, 1] - p[1])]
        )
        loc.add_scan(local, scan[:, 2])
        if k:
            loc.predict(step / 0.1, 0.0, 0.0, 0.1)


def _first_scan_pose(truth, n=5, step=0.3):
    """Where the robot of :func:`_scans_along` took its first scan."""
    return truth[:2] - (n - 1) * step * np.array([math.cos(truth[2]), math.sin(truth[2])])


def test_one_match_pulls_a_wrong_pose_back():
    truth = np.array([8.0, 1.0, 0.2])
    # the estimate starts 0.3 m and 2 degrees off, and knows it is that uncertain
    start = _first_scan_pose(truth) + (0.25, -0.17)
    loc, world = _localizer(bumps, (*start, truth[2] + math.radians(2.0)))
    loc.covariance[:3, :3] = np.diag([0.2**2, 0.2**2, math.radians(2.0) ** 2])
    _scans_along(loc, world, truth[:2], truth[2])
    before = np.hypot(*(loc.pose[:2] - truth[:2]))
    result = loc.correct()
    after = np.hypot(*(loc.pose[:2] - truth[:2]))
    assert result.applied and result.reason == "" and result.relief_m > 0.05
    assert before > 0.25 and after < 0.05, (before, after)
    # one patch of 2.8 m says little about the heading (the closed-loop test below shows the heading settle)
    assert abs(loc.pose[2] - truth[2]) <= math.radians(2.0) + 1e-9
    assert np.hypot(*result.shift[:2]) > 0.2 and result.sigma_m < 0.1


def test_flat_and_unknown_ground_keep_the_odometry():
    from drone_lab.teaming.localization import LocalizerCfg, MapLocalizer

    loc, world = _localizer(flat, (5.0, 0.0, 0.0))
    _scans_along(loc, world, (5.2, 0.1), 0.0)
    pose = loc.pose
    result = loc.correct()
    assert not result.applied and result.reason == "flat" and result.relief_m < 1e-9
    assert np.array_equal(loc.pose, pose)
    # a tilted plane says no more than flat ground: every shift along it fits as well
    loc, world = _localizer(lambda x, y: 0.3 * x + 0.1 * y, (5.0, 0.0, 0.0))
    _scans_along(loc, world, (5.2, 0.1), 0.0)
    assert loc.correct().reason == "flat"
    # a map the drone never saw
    grid = _grid()
    unknown = MapLocalizer(np.full(grid.shape, np.nan), grid, LocalizerCfg())
    unknown.reset((5.0, 0.0, 0.0))
    _scans_along(unknown, World(bumps), (5.2, 0.1), 0.0)
    pose = unknown.pose
    assert unknown.correct().reason == "unknown" and np.array_equal(unknown.pose, pose)
    # odometry alone: the map is never used
    odometry_only = MapLocalizer(World(bumps).drone_map(grid), grid, LocalizerCfg(), use_map=False)
    odometry_only.add_scan(np.zeros((3, 2)), np.zeros(3))
    assert odometry_only.correct().reason == "no_scan"
    assert MapLocalizer(np.zeros(grid.shape), grid).correct().reason == "no_scan"  # nothing scanned yet


def _ledge(x, y):
    """A straight 0.3 m ledge along y at x = 6 m (a smooth step 0.2 m wide)."""
    return 0.3 / (1.0 + np.exp(-(np.asarray(x, dtype=float) - 6.0) / 0.05)) + 0.0 * np.asarray(y, dtype=float)


def test_a_ledge_fixes_the_pose_across_it_only():
    truth = np.array([6.3, 1.0, 0.0])
    loc, world = _localizer(_ledge, (*(_first_scan_pose(truth) + 0.2), 0.0))  # 0.2 m off across and 0.2 m along
    loc.covariance[:3, :3] = np.diag([0.15**2, 0.15**2, math.radians(1.0) ** 2])
    _scans_along(loc, world, truth[:2], truth[2], n=5, step=0.3)
    result = loc.correct()
    assert result.applied
    assert abs(loc.pose[0] - truth[0]) < 0.05  # across the ledge: fixed
    assert abs(loc.pose[1] - (truth[1] + 0.2)) < 0.05  # along it: the odometry's


def test_a_pose_outside_the_window_is_not_trusted():
    truth = np.array([8.0, 1.0, 0.2])
    loc, world = _localizer(bumps, (*(_first_scan_pose(truth) + (0.8, 0.0)), 0.2), window_xy_m=(0.3, 0.3))
    _scans_along(loc, world, truth[:2], truth[2])
    loc.covariance[:3, :3] = np.diag([0.02**2, 0.02**2, math.radians(0.5) ** 2])  # wrongly sure of itself
    pose = loc.pose
    result = loc.correct()
    assert not result.applied and result.reason == "edge" and np.array_equal(loc.pose, pose)
    assert loc.covariance[0, 0] == 4 * 0.02**2  # the next window is twice as wide (still clipped to the limits)


def _walk_curve(terrain, use_map: bool, seed: int) -> dict:
    """A robot walks a 22 m curve under the path follower, steering by its estimate (odometry with the default
    drift; with ``use_map`` a height scan matched every 0.4 s). Returns its errors and matches."""
    from collections import Counter

    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower
    from drone_lab.teaming.localization import (
        DriftingOdometry,
        LocalizerCfg,
        MapLocalizer,
        OdometryDriftCfg,
        wrap_angle,
    )

    grid = _grid()
    world = World(terrain)
    s = np.linspace(0.0, 1.0, 300)
    route = np.column_stack([22.0 * s, 2.5 * np.sin(2.0 * np.pi * s)])
    drift = OdometryDriftCfg()
    odometry = DriftingOdometry(drift, np.random.default_rng(seed))
    loc = MapLocalizer(world.drone_map(grid), grid, LocalizerCfg(), drift, use_map=use_map)
    robot = Walker(route[0].copy(), 0.4)
    loc.reset((*robot.xy, robot.yaw))
    follower = PurePursuitFollower(route, FollowerCfg())
    errors, headings, matches = [], [], Counter()
    for step in range(3000):
        x, y, yaw = loc.pose
        out = follower.compute(x, y, yaw)
        if out.done:
            break
        robot.step((out.vx, out.vy, out.wz), 0.02)
        loc.predict(*odometry.measure(*robot.velocity), 0.02)
        if step % 20 == 0:
            scan = world.height_scan(robot.xy, robot.yaw)
            c, s_ = math.cos(robot.yaw), math.sin(robot.yaw)
            d = scan[:, :2] - robot.xy
            loc.add_scan(np.column_stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]]), scan[:, 2])
            result = loc.correct()
            matches[result.reason or "applied"] += 1
        errors.append(float(np.hypot(*(loc.pose[:2] - robot.xy))))
        headings.append(abs(math.degrees(wrap_angle(loc.pose[2] - robot.yaw))))
    return {
        "final": errors[-1],
        "max": max(errors),
        "mean": float(np.mean(errors)),
        "heading_max": max(headings),
        "matches": dict(matches),
    }


def test_closed_loop_error_stays_bounded_while_odometry_drifts():
    seeds = range(4)
    drifted = [_walk_curve(bumps, False, s) for s in seeds]
    matched = [_walk_curve(bumps, True, s) for s in seeds]
    # odometry alone: the error grows over the walk, to more than a metre for some robots
    assert max(d["final"] for d in drifted) > 1.0 and all(d["final"] > 0.2 for d in drifted)
    assert all(d["matches"] == {"no_scan": d["matches"]["no_scan"]} for d in drifted)  # the map is never used
    # matched against the map: bounded all the way
    for d in matched:
        assert d["max"] < 0.15 and d["mean"] < 0.07 and d["heading_max"] < 3.0, d
        assert d["matches"].get("applied", 0) > 40 and set(d["matches"]) == {"applied"}, d
    # flat ground: nothing to match, every match is skipped and the estimate is the odometry's
    for s in seeds:
        flat_map = _walk_curve(flat, True, s)
        assert set(flat_map["matches"]) == {"flat"}
        assert flat_map["final"] == _walk_curve(flat, False, s)["final"]


if __name__ == "__main__":
    main_for(globals(), "test_teaming_localization")
