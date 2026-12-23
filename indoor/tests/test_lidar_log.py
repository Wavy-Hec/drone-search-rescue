"""The laser logs and the trajectory errors that the C++ SLAM (``lidar_slam/``) is measured with."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lidar_log = load("make_lidar_log")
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
    got = lidar_log.cast(room(), 0.1, np.array([1.33, 2.27]), angles, 8.0)
    np.testing.assert_allclose(got, [to_the_wall(1.33, 2.27, a) for a in angles], atol=1e-9)


def test_a_wall_out_of_range_gives_no_echo():
    angles = np.linspace(-math.pi, math.pi, 721)
    true = np.array([to_the_wall(1.33, 2.27, a) for a in angles])
    got = lidar_log.cast(room(), 0.1, np.array([1.33, 2.27]), angles, 2.0)
    np.testing.assert_array_equal(np.isinf(got), true > 2.0)


def test_the_robot_drives_the_path_to_its_end():
    path = np.array([[1.0, 1.0 + 0.1 * i] for i in range(20)] + [[1.0 + 0.1 * i, 3.0] for i in range(30)])
    poses = lidar_log.drive(path)
    steps = np.hypot(*np.diff(poses[:, :2], axis=0).T)
    assert steps.max() <= lidar_log.SPEED * lidar_log.DT + 1e-9
    assert np.abs(np.diff(np.unwrap(poses[:, 2]))).max() <= lidar_log.TURN_RATE * lidar_log.DT + 1e-9
    assert np.hypot(*(poses[-1, :2] - path[-1])) < 0.4
    off = np.hypot(poses[:, None, 0] - path[None, :, 0], poses[:, None, 1] - path[None, :, 1]).min(axis=1)
    assert off.max() < 0.2  # it cuts the corner a little


@pytest.mark.parametrize("drift", [0.0, 1.0])
def test_the_log_holds_what_the_robot_measured(tmp_path, drift):
    truth = lidar_log.drive(np.array([[1.0 + 0.1 * i, 2.0] for i in range(30)]))
    last = lidar_log.write_log(tmp_path / "room", room(), truth, np.random.default_rng(1), 0.01, 0.0, drift)
    lines = (tmp_path / "room.log").read_text().splitlines()
    head = [float(v) for v in lines[0].split()]
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])
    assert len(head) == 6
    assert rows.shape == (len(truth), 4 + lidar_log.RAYS)
    np.testing.assert_allclose(rows[0, 1:4], truth[0], atol=1e-6)  # both start at the true pose
    np.testing.assert_allclose(rows[-1, 1:4], last, atol=1e-6)
    assert np.allclose(rows[:, 1:4], truth, atol=1e-5) == (drift == 0.0)

    # the ranges are those of the true pose, from where the laser sits on the robot
    pose, k = truth[-1], 77
    c, s = math.cos(pose[2]), math.sin(pose[2])
    sensor = pose[:2] + [c * head[4] - s * head[5], s * head[4] + c * head[5]]
    assert rows[-1, 4 + k] == pytest.approx(to_the_wall(*sensor, pose[2] + head[0] + k * head[1]), abs=0.05)

    tum = scorer.read_tum(tmp_path / "room.truth.tum")
    np.testing.assert_allclose(tum[:, 1:3], truth[:, :2], atol=1e-6)
    np.testing.assert_allclose(np.cos(tum[:, 3] - truth[:, 2]), 1.0, atol=1e-9)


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
