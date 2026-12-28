"""From the pictures of a camera that measures depth, and the boxes of a detector, to people and obstacles."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

from indoor_sar.depth_camera import EYE, FOCAL_LENGTH, HEIGHT, TILT, WIDTH, Detector, shot


def picture(*bodies: tuple[float, ...]) -> tuple[np.ndarray, list[list[float]]]:
    """The depth of every pixel, with the floor and boxes ``x0, x1, y0, y1, z0, z1`` ahead of the robot [m].

    Also returns what a perfect detector says: a box around each of the bodies, with the score 0.7.
    """
    assert pytest.approx(446.8, abs=0.1) == FOCAL_LENGTH  # else both would be wrong
    v, u = np.mgrid[:HEIGHT, :WIDTH] + 0.5
    c, s = math.cos(TILT), math.sin(TILT)
    right, low = (u - WIDTH / 2) / FOCAL_LENGTH, (v - HEIGHT / 2) / FOCAL_LENGTH
    ray = np.stack([c - s * low, -right, -s - c * low], axis=-1)  # as far as the depth grows by 1 m
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    depth = [np.where(ray[..., 2] < 0, -EYE[2] / ray[..., 2], np.inf)]
    for x0, x1, y0, y1, z0, z1 in bodies:
        a, b = (np.array([x0, y0, z0]) - EYE) / ray, (np.array([x1, y1, z1]) - EYE) / ray
        enter, leave = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
        depth.append(np.where((enter < leave) & (enter > 0), enter, np.inf))
    nearest = np.min(depth, axis=0)
    boxes = []
    for body in depth[1:]:
        rows, columns = np.nonzero(np.isfinite(body) & (body == nearest))
        boxes.append([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1, 0.7])
    return nearest, boxes


PERSON = (2.2, 2.8, -0.8, 0.8, 0.0, 0.36)  # lies on the floor, across the way of the robot
WALL = (3.4, 3.6, -3.0, 3.0, 0.0, 2.8)


def inside(points: np.ndarray, body: tuple[float, ...], margin: float = 0.05) -> np.ndarray:
    x0, x1, y0, y1, _, _ = body
    x, y = points.T
    return (x > x0 - margin) & (x < x1 + margin) & (y > y0 - margin) & (y < y1 + margin)


def test_somebody_in_front_of_a_wall():
    depth, (person, _) = picture(PERSON, WALL)
    seen = shot(depth, [person])
    ((score, points),) = seen.people
    assert score == 0.7
    assert inside(points, PERSON).all()  # not the wall, which is in the box, too, nor the floor
    assert np.ptp(points[:, 1]) > 1.5  # all of them
    assert len(points) > 50


def test_whatever_stands_or_lies_on_the_floor_is_an_obstacle():
    depth, _ = picture(PERSON, WALL)
    obstacles = shot(depth, []).obstacles
    person, wall = inside(obstacles, PERSON), inside(obstacles, WALL)
    assert person.sum() > 50 and wall.sum() > 20
    assert (person | wall).all()  # not the floor itself
    far_away = (4.2, 4.6, -3.0, 3.0, 0.0, 2.8)
    assert len(shot(picture(far_away)[0], []).obstacles) == 0  # the depth is not exact enough there


def test_left_is_left():
    on_the_left = (2.2, 2.8, 0.4, 1.0, 0.0, 0.5)
    depth, boxes = picture(on_the_left)
    assert boxes[0][2] < WIDTH / 2
    assert inside(shot(depth, boxes).people[0].points, on_the_left).all()


def test_a_pole_in_front_of_somebody_is_not_them():
    pole = (1.6, 1.65, -0.05, 0.0, 0.0, 2.0)
    depth, (_, person) = picture(pole, PERSON)
    ((_, points),) = shot(depth, [person]).people
    assert inside(points, PERSON).all()


def test_of_two_in_a_box_the_nearer_one_counts():
    behind = (4.2, 4.8, -0.8, 0.8, 0.0, 0.9)
    depth, boxes = picture(PERSON, behind)
    around = [*np.min([box[:2] for box in boxes], axis=0), *np.max([box[2:4] for box in boxes], axis=0), 0.6]
    ((_, points),) = shot(depth, [around]).people
    assert inside(points, PERSON).all()


def test_one_point_for_every_5_cm():
    depth, boxes = picture(PERSON, WALL)
    seen = shot(depth, boxes)
    for points in (*(person.points for person in seen.people), seen.obstacles):
        assert len(np.unique(np.floor(points / 0.05), axis=0)) == len(points)


@pytest.mark.parametrize("nothing", [0.0, np.inf, np.nan])
def test_without_depth_nobody_is_anywhere(nothing):
    seen = shot(np.full((HEIGHT, WIDTH), nothing), [[10, 10, 300, 300, 0.5]])
    assert seen.people == []
    assert seen.obstacles.shape == (0, 2)


def test_a_box_beyond_the_picture_and_one_with_nobody_in_it():
    depth, ((x1, y1, x2, y2, score), _) = picture(PERSON, WALL)
    beyond, empty = [x1, y1, x2, HEIGHT + 40, score], [x1, y1, x1 + 3, y1 + 3, score]
    ((_, points),) = shot(depth, [beyond, empty, [-20, -9, 1, 1, score]]).people
    assert inside(points, PERSON).all()


FAKE_DETECTOR = f"""
import os, sys
if not os.path.isfile(sys.argv[1]) or sys.argv[2:] != ["--weights", "w.pt", "--size", "848", "480"]:
    sys.exit(f"what is this? {{sys.argv}}")
size = {3 * WIDTH * HEIGHT}
while len(picture := sys.stdin.buffer.read(size)) == size:
    print([[1.5, 2.0, 3.0, 4.0, picture[0] / 255]] if picture[0] else [], flush=True)
"""


def fake_python(tmp_path, code: str) -> str:
    """An interpreter that runs this code, and not the script it is told to. It does not take the packages of others."""
    (tmp_path / "detector.py").write_text(code)
    libraries = os.environ.get("LD_LIBRARY_PATH", "")  # those of our own Python
    python = tmp_path / "python"
    python.write_text(f"""#!/bin/sh
[ -z "$PYTHONPATH$PYTHONHOME$LD_LIBRARY_PATH$LD_PRELOAD" ] || exit 1
exec env LD_LIBRARY_PATH="{libraries}" "{sys.executable}" "{tmp_path / "detector.py"}" "$@"
""")
    python.chmod(0o755)
    return str(python)


def test_the_detector_is_a_program_of_its_own(tmp_path, monkeypatch):
    python = fake_python(tmp_path, FAKE_DETECTOR)
    monkeypatch.setenv("PYTHONPATH", "somewhere")
    monkeypatch.setenv("LD_LIBRARY_PATH", "somewhere")
    with Detector(python, "--weights", "w.pt") as detector:
        white = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
        assert detector.find(white) == [[1.5, 2.0, 3.0, 4.0, 1.0]]
        assert detector.find(white[:, ::-1]) == [[1.5, 2.0, 3.0, 4.0, 1.0]]  # its rows are not one after the other
        assert detector.find(0 * white) == []
    assert detector.process.returncode == 0


def test_a_detector_that_cannot_start_is_reported_at_once(tmp_path):
    with pytest.raises(RuntimeError, match="detector has ended"):
        Detector(fake_python(tmp_path, "import sys; sys.exit('no weights')"))


@pytest.mark.parametrize("size, kind", [((480, 640, 3), np.uint8), ((480, 848, 3), np.float32)])
def test_a_picture_of_another_size_or_kind_is_a_mistake(tmp_path, size, kind):
    detector = Detector(fake_python(tmp_path, FAKE_DETECTOR), "--weights", "w.pt")
    with detector, pytest.raises(ValueError, match="848"):
        detector.find(np.zeros(size, kind))


def test_closing_twice_does_no_harm(tmp_path):
    detector = Detector(fake_python(tmp_path, FAKE_DETECTOR), "--weights", "w.pt")
    detector.process.kill()
    detector.close()
    detector.close()
