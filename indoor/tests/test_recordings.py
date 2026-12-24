"""The recordings of real robots: reading them, and checking a map without a ground truth."""

from __future__ import annotations

import gzip
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert(tmp_path: Path, lines: list[str], name: str = "robot.log.gz") -> tuple[list[float], np.ndarray]:
    source, log = tmp_path / name, tmp_path / "out" / "robot.log"
    source.write_bytes(gzip.compress("\n".join(lines).encode()) if name.endswith("gz") else "\n".join(lines).encode())
    script = [sys.executable, SCRIPTS / "convert_recording.py", source, log]
    done = subprocess.run(script, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    head, *rows = log.read_text().splitlines()
    return [float(v) for v in head.split()], np.array([[float(v) for v in row.split()] for row in rows])


def points(ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
    seen = np.isfinite(ranges)
    return ranges[seen, None] * np.column_stack([np.cos(angles[seen]), np.sin(angles[seen])])


def test_a_carmen_log(tmp_path):
    ranges = " ".join(["2.5"] * 360 + ["81.91"])
    lines = [
        "# message_name [message contents] ipc_timestamp",
        f"FLASER 361 {ranges} 9 9 9 5.0 7.0 {math.pi / 2} 100.0 host 0.1",
        f"FLASER 361 {ranges} 9 9 9 5.0 8.0 {math.pi / 2} 100.2 host 0.3",
    ]
    head, rows = convert(tmp_path, lines, "robot.log")
    assert head == pytest.approx([-math.pi / 2, math.radians(0.5), 0.1, 81.0, 0.0, 0.0])
    np.testing.assert_allclose(rows[:, 0], [0.0, 0.2])
    np.testing.assert_allclose(rows[:, 1:4], [[0, 0, 0], [1, 0, 0]], atol=1e-6)  # it drove ahead, by its odometry
    assert rows.shape == (2, 4 + 361) and (rows[:, 4:-1] == 2.5).all() and np.isinf(rows[:, -1]).all()


def test_the_older_format_goes_by_the_order_of_its_lines(tmp_path):
    """An odometry line is 0.1 s, and a scan belongs between the third and the fourth odometry line before it."""
    lines = []
    for i, heading in enumerate([176.0, 178.0, 180.0, -178.0, -176.0, -174.0]):  # on across 180 degrees, 5 cm a line
        lines.append(f"POS {i} 404130: {5.0 * i} 0.0 {heading}")
        if i >= 3:
            scan = " ".join(str(100 + ray) for ray in range(180))
            lines.append(f"LASER-RANGE {i} 109126 0 180 180.0: {scan}")
    head, rows = convert(tmp_path, lines)
    assert head[:2] == pytest.approx([-math.pi / 2, math.radians(1.0)])
    np.testing.assert_allclose(rows[:, 0], [0.0, 0.1, 0.2])
    np.testing.assert_allclose(np.degrees(rows[:, 3]), [0.0, 2.0, 4.0], atol=1e-3)
    first = math.radians(177.0)
    np.testing.assert_allclose(rows[2, 1:3], [0.1 * math.cos(first), -0.1 * math.sin(first)], atol=1e-5)
    np.testing.assert_allclose(rows[:, 4:], np.tile(np.arange(1.0, 2.795, 0.01), (3, 1)))


def test_a_file_without_scans_is_refused(tmp_path):
    (tmp_path / "empty.log").write_text("PARAM robot_length 0.5\n")
    with pytest.raises(SystemExit, match="FLASER"):
        load("convert_recording").read(tmp_path / "empty.log")


def test_walls_drawn_twice_are_found_where_the_robot_comes_back():
    """Two rounds through a room with a corner. In the second round the trajectory is 21 cm and 2 degrees off."""
    maker, check = load("make_lidar_log"), load("check_returns")
    occupied = np.ones((70, 90), dtype=bool)
    occupied[1:-1, 1:-1] = False
    occupied[40:, 50:] = True
    corners = np.array([[1.5, 1.5], [7.0, 1.5], [7.0, 3.0], [3.5, 3.0], [3.5, 5.5], [1.5, 5.5], [1.5, 1.5]])
    steps = [np.linspace(a, b, 12, endpoint=False) for a, b in zip(corners[:-1], corners[1:], strict=True)]
    truth = maker.drive(np.concatenate(steps * 2))
    angles = np.radians(np.arange(0.0, 360.0, 2.0))
    ranges = np.array([maker.cast(occupied, 0.1, pose[:2], angles + pose[2], 12.0) for pose in truth])
    t = 0.1 * np.arange(len(truth))
    second = t > t[-1] / 2 + 5.0
    moved = truth + np.outer(second, [0.18, -0.11, math.radians(2.0)])
    apart = t[-1] / 2 - 3.0

    right = check.returns(ranges, angles, np.column_stack([t, truth]), apart=apart, pairs=60)
    assert len(right) > 20 and right[:, 2].max() < 0.03
    wrong = check.returns(ranges, angles, np.column_stack([t, moved]), apart=apart, pairs=60)
    across = (wrong[:, 0] > t[-1] / 2 + 5.0) & (wrong[:, 1] < t[-1] / 2 + 5.0)
    assert across.sum() > 20
    assert np.degrees(np.median(wrong[across, 3])) == pytest.approx(2.0, abs=0.2)
    assert np.median(wrong[across, 2]) == pytest.approx(math.hypot(0.18, 0.11), abs=0.05)


def test_a_bare_corridor_says_nothing_about_the_way_along_it():
    maker, check = load("make_lidar_log"), load("check_returns")
    occupied = np.ones((22, 400), dtype=bool)
    occupied[1:-1, :] = False  # 40 m long and open at both ends
    angles = np.radians(np.arange(0.0, 360.0, 2.0))
    poses = np.array([[20.0, 1.1, 0.0], [20.2, 1.1, 0.0]])
    a, b = (maker.cast(occupied, 0.1, pose[:2], angles, 12.0) for pose in poses)
    assert check.lay_on(points(b, angles), points(a, angles), check.between(poses[0], poses[1])) is None


def test_two_different_rooms_do_not_fit():
    maker, check = load("make_lidar_log"), load("check_returns")
    angles = np.radians(np.arange(0.0, 360.0, 2.0))
    seen = []
    for height, width in ((60, 80), (50, 110)):
        occupied = np.ones((height, width), dtype=bool)
        occupied[1:-1, 1:-1] = False
        seen.append(points(maker.cast(occupied, 0.1, np.array([2.5, 2.5]), angles, 12.0), angles))
    assert check.lay_on(seen[1], seen[0], np.zeros(3)) is None
    assert check.lay_on(seen[0], seen[0], np.array([0.2, -0.1, 0.05])) == pytest.approx(np.zeros(3), abs=1e-3)


def test_the_picture_shows_the_walls_where_they_are(tmp_path):
    pytest.importorskip("matplotlib")
    maker, draw = load("make_lidar_log"), load("draw_map")
    from indoor_sar.lidar_log import DriveLog

    occupied = np.ones((42, 52), dtype=bool)
    occupied[1:-1, 1:-1] = False
    truth = maker.drive(np.array([[1.0 + 0.1 * i, 2.0] for i in range(30)]))
    with DriveLog(tmp_path / "room", sensor=maker.SENSOR, range_noise=0.0) as log:
        maker.record(log, occupied, truth)
    with open(tmp_path / "room.log") as file:
        head = [float(v) for v in file.readline().split()]
        rows = np.loadtxt(file)
    ends = draw.walls(rows[:, 4:], head, draw.read_tum(tmp_path / "room.truth.tum")[:, 1:4])
    np.testing.assert_allclose([ends.min(axis=0), ends.max(axis=0)], [[0.1, 0.1], [5.1, 4.1]], atol=0.02)

    grid = np.full((1200, 1200), 205, dtype=np.uint8)  # 2.5 m to the left of the start and 1.5 m to its right
    grid[560:640, 570:650] = 0
    grid[561:639, 571:649] = 254
    (tmp_path / "room.pgm").write_bytes(b"P5\n1200 1200\n255\n" + grid.tobytes())
    np.testing.assert_array_equal(draw.read_map(tmp_path / "room.pgm"), grid)
    tum = tmp_path / "room.truth.tum"
    files = [tmp_path / "room.log", tum, tmp_path / "room.pgm", "--truth", tum, "--out", tmp_path / "room.png"]
    script = [sys.executable, SCRIPTS / "draw_map.py", *files]
    done = subprocess.run(script, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "room.png").read_bytes().startswith(b"\x89PNG")
