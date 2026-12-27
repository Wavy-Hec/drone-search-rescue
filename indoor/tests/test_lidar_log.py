"""The recorded drives for the SLAM, and the errors its trajectory is measured with."""

from __future__ import annotations

import io
import math
import sys

import numpy as np
import pytest

import make_lidar_log as maker
from drone_lab.teaming.localization import integrate_pose
from evaluate_trajectory import errors, read_log, read_tum
from indoor_sar.lidar_log import DriveLog
from indoor_sar.people import Shot, Sighting
from indoor_sar.standin import cast, exploration_path, legs, make_floor


def room() -> np.ndarray:
    """Free from x = 0.1 to 5.1 m and from y = 0.1 to 4.1 m, walls around it."""
    occupied = np.ones((42, 52), dtype=bool)
    occupied[1:-1, 1:-1] = False
    return occupied


def to_the_wall(x: float, y: float, angle: float) -> float:
    """Distance from a point in :func:`room` to its wall, by geometry."""
    c, s = math.cos(angle), math.sin(angle)
    along_x = ((5.1 if c > 0 else 0.1) - x) / c if abs(c) > 1e-9 else math.inf
    along_y = ((4.1 if s > 0 else 0.1) - y) / s if abs(s) > 1e-9 else math.inf
    return min(along_x, along_y)


def test_the_laser_measures_the_distance_to_the_wall():
    angles = np.linspace(-math.pi, math.pi, 721)
    got = cast(room(), 0.1, np.array([1.33, 2.27]), angles, 8.0)
    np.testing.assert_allclose(got, [to_the_wall(1.33, 2.27, a) for a in angles], atol=1e-9)


def test_a_wall_out_of_range_gives_no_echo():
    angles = np.linspace(-math.pi, math.pi, 721)
    true = np.array([to_the_wall(1.33, 2.27, a) for a in angles])
    got = cast(room(), 0.1, np.array([1.33, 2.27]), angles, 2.0)
    np.testing.assert_array_equal(np.isinf(got), true > 2.0)


def test_the_robot_drives_the_path_to_its_end():
    path = np.array([[1.0, 1.0 + 0.1 * i] for i in range(20)] + [[1.0 + 0.1 * i, 3.0] for i in range(30)])
    poses = maker.drive(path)
    steps = np.hypot(*np.diff(poses[:, :2], axis=0).T)
    assert steps.max() <= maker.SPEED * maker.DT + 1e-9
    assert np.abs(np.diff(np.unwrap(poses[:, 2]))).max() <= maker.TURN_RATE * maker.DT + 1e-9
    assert np.hypot(*(poses[-1, :2] - path[-1])) < 0.4
    off = np.hypot(poses[:, None, 0] - path[None, :, 0], poses[:, None, 1] - path[None, :, 1]).min(axis=1)
    assert off.max() < 0.2  # it cuts the corner a little


def test_the_log_holds_what_the_robot_measured(tmp_path):
    corner = [[1.0 + 0.1 * i, 1.0] for i in range(25)] + [[3.5, 1.0 + 0.1 * i] for i in range(25)]
    truth = maker.drive(np.array(corner))
    assert np.ptp(truth[:, 2]) > 1.2  # it turns
    logs = {}
    for name, drift in (("none", 0.0), ("some", 1.0), ("again", 1.0)):
        with DriveLog(tmp_path / name, sensor=maker.SENSOR, range_noise=0.01, drift=drift, seed=1) as log:
            maker.record(log, room(), truth)
        logs[name] = (tmp_path / f"{name}.log").read_text()
    assert logs["some"] == logs["again"]  # the same seed, the same noise

    off = {}
    for name in ("none", "some"):
        lines = logs[name].splitlines()
        head = [float(v) for v in lines[0].split()]
        rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])
        assert len(head) == 7 and head[6] == 0.0
        assert rows.shape == (len(truth), 4 + 360)
        np.testing.assert_allclose(rows[0, 1:4], truth[0], atol=1e-6)  # both start at the true pose
        off[name] = np.hypot(*(rows[:, 1:3] - truth[:, :2]).T).max()
        # the ranges are those of the true pose, from where the laser sits on the robot
        for pose, ranges in zip(truth[::7], rows[::7, 4:], strict=True):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            sensor = pose[:2] + [c * head[4] - s * head[5], s * head[4] + c * head[5]]
            walls = [to_the_wall(*sensor, pose[2] + head[0] + k * head[1]) for k in range(360)]
            assert np.abs(ranges - walls).max() < 0.05
            assert np.std(ranges - walls) == pytest.approx(0.01, rel=0.2)  # the noise asked for
    assert off["none"] < 1e-5  # what is left is rounding
    assert off["some"] > 0.03

    tum = read_tum(tmp_path / "some.truth.tum")
    np.testing.assert_allclose(tum[:, 1:3], truth[:, :2], atol=1e-6)
    np.testing.assert_allclose(np.cos(tum[:, 3] - truth[:, 2]), 1.0, atol=1e-9)


@pytest.mark.parametrize("backwards", [False, True])
def test_every_ray_of_a_turning_laser_starts_where_the_robot_is_by_then(tmp_path, backwards):
    truth = np.array([[1.0, 1.0, 3.1], [1.05, 1.02, -3.083]])  # one step of 0.1 s; the heading passes 180 degrees
    with DriveLog(tmp_path / "turning", 4, sensor=maker.SENSOR, time_step=0.025, range_noise=0.0) as log:
        maker.record(log, room(), truth, backwards)
    lines = (tmp_path / "turning.log").read_text().splitlines()
    head, first, last = (np.array(line.split(), float) for line in lines)
    assert head[6] == 0.025
    np.testing.assert_allclose(first[1:4], truth[0], atol=1e-6)  # the odometry is that of the ray measured first
    for k in range(4):
        way = (3 - k if backwards else k) / 4  # the share of the step the robot has gone when ray k is measured
        x, y, yaw = 1.0 + 0.05 * way, 1.0 + 0.02 * way, 3.1 + 0.1 * way
        sensor = x + maker.SENSOR[0] * math.cos(yaw), y + maker.SENSOR[0] * math.sin(yaw)
        assert first[4 + k] == pytest.approx(to_the_wall(*sensor, yaw + head[0] + k * head[1]), abs=2e-4)
        sensor = 1.05 + maker.SENSOR[0] * math.cos(-3.083), 1.02 + maker.SENSOR[0] * math.sin(-3.083)
        assert last[4 + k] == pytest.approx(to_the_wall(*sensor, -3.083 + head[0] + k * head[1]), abs=1e-4)  # it stands


def test_the_option_turning_only_changes_the_later_rays(tmp_path, monkeypatch):
    logs = []
    for option in ([], ["--turning"], ["--turning", "backwards"]):
        command = ["make_lidar_log.py", "--seed", "203", "--out", str(tmp_path), "--range-noise", "0", *option]
        monkeypatch.setattr(sys, "argv", command)
        maker.main()
        head, *rows = (tmp_path / "floor_203.log").read_text().splitlines()
        logs.append((float(head.split()[6]), np.array([row.split() for row in rows], float)))
    (at_once, a), (turning, b), (_, c) = logs
    assert at_once == 0.0
    assert maker.RAYS * turning == pytest.approx(maker.DT, rel=1e-5)
    np.testing.assert_array_equal(a[:, :5], b[:, :5])  # time, odometry and the first ray
    np.testing.assert_array_equal(a[:, [0, 1, 2, 3, -1]], c[:, [0, 1, 2, 3, -1]])  # and the last one
    for turned in (b, c):
        assert not np.array_equal(a[:, 5:-1], turned[:, 5:-1])


def test_a_reader_gets_what_the_robot_measured_and_nothing_else(tmp_path):
    reader, angles = io.StringIO(), np.linspace(-math.pi, math.pi, 90, endpoint=False)
    with DriveLog(tmp_path / "drive", rays=90, seed=2, reader=reader) as log:
        assert log.speed.tolist() == [0.0, 0.0, 0.0]
        for i in range(20):
            pose = np.array([1.0 + 0.05 * i, 2.0, 0.0])
            log.add(0.1 * i, pose, cast(room(), 0.1, pose[:2], angles, 8.0))
            assert not i or 0.0 < abs(log.speed[0] - 0.5) < 0.25  # it measures 0.5 m/s, but not exactly
    assert reader.getvalue() == (tmp_path / "drive.log").read_text()
    odometry = np.array([line.split()[1:4] for line in reader.getvalue().splitlines()[1:]], dtype=float)
    assert 0.005 < np.abs(odometry[-1] - pose).max() < 0.3  # not the true pose


def test_a_robot_on_a_curve_measures_no_motion_to_the_side(tmp_path):
    pose = np.zeros(3)
    with DriveLog(tmp_path / "curve", rays=4, drift=0.0) as log:
        for i in range(10):
            log.add(0.1 * i, pose, np.full(4, 2.0))
            pose = integrate_pose(pose, 0.5, 0.0, 1.0, 0.1)
    assert log.speed == pytest.approx([0.5, 0.0, 1.0])


def test_a_log_is_read_back_without_what_the_camera_has_seen(tmp_path):
    with DriveLog(tmp_path / "drive", rays=4, range_noise=0.0, drift=0.0) as log:
        log.add(0.0, np.zeros(3), np.array([1.0, 2.0, 3.0, math.inf]))
        log.picture(Shot([Sighting(0.8, np.array([[1.0, 0.5]]))], np.array([[1.0, 0.5], [2.0, 0.1]])))
        log.add(0.1, np.array([0.05, 0.0, 0.0]), np.full(4, 2.5))
    head, rows = read_log(tmp_path / "drive.log")
    assert head == pytest.approx([-math.pi, math.pi / 2, 0.1, 8.0, 0.12, 0.0, 0.0])
    assert rows.tolist() == [[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, math.inf], [0.1, 0.05, 0.0, 0.0, 2.5, 2.5, 2.5, 2.5]]


def test_a_log_can_be_read_while_it_is_written(tmp_path):
    with DriveLog(tmp_path / "live", rays=4) as log:
        log.add(0.0, np.zeros(3), np.full(4, 2.0))
        lines = (tmp_path / "live.log").read_text().splitlines()
    assert len(lines) == 2 and len(lines[1].split()) == 4 + 4


def trajectory() -> np.ndarray:
    t = np.arange(50) * 0.1
    return np.column_stack([t, np.cos(t), 2.0 * np.sin(t), t - 3.0])


def test_the_true_trajectory_has_no_error():
    e = errors(trajectory(), trajectory())
    assert e == {"poses": 50, "rmse_m": 0.0, "max_m": 0.0, "end_m": 0.0, "max_yaw_deg": pytest.approx(0.0, abs=1e-9)}


def test_a_shifted_trajectory_is_off_by_the_shift_until_it_is_aligned():
    moved = trajectory() + [0.0, 0.3, 0.4, math.radians(5.0)]
    e = errors(moved, trajectory())
    assert (e["rmse_m"], e["max_m"], e["end_m"]) == pytest.approx((0.5, 0.5, 0.5))
    assert e["max_yaw_deg"] == pytest.approx(5.0)
    assert errors(moved, trajectory(), aligned=True)["max_m"] == pytest.approx(0.0, abs=1e-9)


def test_aligning_undoes_a_turn():
    truth, c, s = trajectory(), math.cos(0.4), math.sin(0.4)
    turned = np.column_stack([
        truth[:, 0], c * truth[:, 1] - s * truth[:, 2] + 1.0, s * truth[:, 1] + c * truth[:, 2], truth[:, 3] + 0.4
    ])  # fmt: skip
    assert errors(turned, truth)["max_m"] > 0.5
    e = errors(turned, truth, aligned=True)
    assert e["max_m"] == pytest.approx(0.0, abs=1e-9)
    assert e["max_yaw_deg"] == pytest.approx(0.0, abs=1e-6)


def test_poses_are_compared_at_the_same_time():
    late = trajectory()[10:40:3]  # fewer poses, and a later start
    assert errors(late, trajectory())["poses"] == 10
    assert errors(late, trajectory())["max_m"] == 0.0
    with pytest.raises(ValueError):
        errors(trajectory() + [100.0, 0.0, 0.0, 0.0], trajectory())


def test_a_way_is_cut_where_it_turns_back():
    out = np.array([[0.1 * i, 0.0] for i in range(31)])  # 3 m into a dead end
    way = np.concatenate([out, out[-2::-1], [[0.0, 0.1 * i] for i in range(1, 20)]])  # back, and off to the left
    pieces = legs(way)
    assert len(pieces) == 2  # a corner of 90 degrees is no reason to stop
    np.testing.assert_allclose(pieces[0][-1], [3.0, 0.0], atol=0.11)
    np.testing.assert_allclose(pieces[1][0], [3.0, 0.0], atol=0.11)
    np.testing.assert_allclose(np.concatenate(pieces), way)
    assert len(legs(out)) == 1


def test_the_way_to_walk_starts_at_the_robot_and_keeps_away_from_walls():
    occupied, start = make_floor(3, (12.0, 12.0))
    near, far = (exploration_path(occupied, start, 0.1, room_m=room) for room in (0.0, 1.2))
    np.testing.assert_allclose(near[0], (np.array(start)[::-1] + 0.5) * 0.1, atol=0.11)
    walls = (np.argwhere(occupied)[:, ::-1] + 0.5) * 0.1
    gap = [np.mean([np.hypot(*(walls - point).T).min() for point in path]) for path in (near, far)]
    assert gap[1] > gap[0] + 0.05


def test_a_piece_too_short_to_steer_along_is_left_out():
    there = np.array([[0.05 * i, 0.0] for i in range(41)])  # 2 m
    back = np.array([[2.0 - 0.05 * i, 0.0] for i in range(1, 8)])  # and 0.35 m back
    assert len(legs(np.concatenate([there, back]))) == 1
