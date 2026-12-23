"""The laser logs and the trajectory errors that the C++ SLAM (``lidar_slam/``) is measured with."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from indoor_sar.lidar_log import DriveLog
from indoor_sar.standin import exploration_path, legs, make_floor

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


maker = load("make_lidar_log")
scorer = load("evaluate_trajectory")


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
    got = maker.cast(room(), 0.1, np.array([1.33, 2.27]), angles, 8.0)
    np.testing.assert_allclose(got, [to_the_wall(1.33, 2.27, a) for a in angles], atol=1e-9)


def test_a_wall_out_of_range_gives_no_echo():
    angles = np.linspace(-math.pi, math.pi, 721)
    true = np.array([to_the_wall(1.33, 2.27, a) for a in angles])
    got = maker.cast(room(), 0.1, np.array([1.33, 2.27]), angles, 2.0)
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
        assert len(head) == 6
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
    assert off["none"] < 0.03 < off["some"]

    tum = scorer.read_tum(tmp_path / "some.truth.tum")
    np.testing.assert_allclose(tum[:, 1:3], truth[:, :2], atol=1e-6)
    np.testing.assert_allclose(np.cos(tum[:, 3] - truth[:, 2]), 1.0, atol=1e-9)


def test_a_log_can_be_read_while_it_is_written(tmp_path):
    with DriveLog(tmp_path / "live", rays=4) as log:
        log.add(0.0, np.zeros(3), np.full(4, 2.0))
        lines = (tmp_path / "live.log").read_text().splitlines()
    assert len(lines) == 2 and len(lines[1].split()) == 4 + 4


def trajectory() -> np.ndarray:
    t = np.arange(50) * 0.1
    return np.column_stack([t, np.cos(t), 2.0 * np.sin(t), t - 3.0])


def test_the_true_trajectory_has_no_error():
    e = scorer.errors(trajectory(), trajectory())
    assert e == {"poses": 50, "rmse_m": 0.0, "max_m": 0.0, "end_m": 0.0, "max_yaw_deg": pytest.approx(0.0, abs=1e-9)}


def test_a_shifted_trajectory_is_off_by_the_shift_until_it_is_aligned():
    moved = trajectory() + [0.0, 0.3, 0.4, math.radians(5.0)]
    e = scorer.errors(moved, trajectory())
    assert (e["rmse_m"], e["max_m"], e["end_m"]) == pytest.approx((0.5, 0.5, 0.5))
    assert e["max_yaw_deg"] == pytest.approx(5.0)
    assert scorer.errors(moved, trajectory(), aligned=True)["max_m"] == pytest.approx(0.0, abs=1e-9)


def test_aligning_undoes_a_turn():
    truth, c, s = trajectory(), math.cos(0.4), math.sin(0.4)
    turned = np.column_stack([
        truth[:, 0], c * truth[:, 1] - s * truth[:, 2] + 1.0, s * truth[:, 1] + c * truth[:, 2], truth[:, 3] + 0.4
    ])  # fmt: skip
    assert scorer.errors(turned, truth)["max_m"] > 0.5
    e = scorer.errors(turned, truth, aligned=True)
    assert e["max_m"] == pytest.approx(0.0, abs=1e-9)
    assert e["max_yaw_deg"] == pytest.approx(0.0, abs=1e-6)


def test_poses_are_compared_at_the_same_time():
    late = trajectory()[10:40:3]  # fewer poses, and a later start
    assert scorer.errors(late, trajectory())["poses"] == 10
    assert scorer.errors(late, trajectory())["max_m"] == 0.0
    with pytest.raises(ValueError):
        scorer.errors(trajectory() + [100.0, 0.0, 0.0, 0.0], trajectory())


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
