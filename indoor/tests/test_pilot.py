"""The C++ pilot as a process of its own, and a robot that is steered by it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from indoor_sar.lidar_log import DriveLog
from indoor_sar.people import Body, Shot, write_people
from indoor_sar.pilot import (
    MAP_CELL,
    PROGRAM,
    Pilot,
    SimulatedCamera,
    area_seen,
    from_start,
    read_moment,
    to_floor,
)
from indoor_sar.standin import cast

needs_pilot = pytest.mark.skipif(not PROGRAM.is_file(), reason="scripts/check.sh lidar_slam explorer builds the pilot")

CELL = 0.1  # [m]
NOT_SEARCHED = 230  # a pixel of a map: free, but the camera has not looked there well enough


def two_rooms() -> np.ndarray:
    """Two rooms of 4 m x 4 m side by side, with a door of 1.2 m between them."""
    occupied = np.ones((42, 83), dtype=bool)
    occupied[1:-1, 1:41] = occupied[1:-1, 42:-1] = False
    occupied[14:26, 41] = False
    return occupied


@needs_pilot
def test_the_pilot_answers_every_scan_at_once(tmp_path):
    with Pilot() as pilot, DriveLog(tmp_path / "drive", rays=180, sensor=(0.0, 0.0), reader=pilot) as log:
        for i in range(3):
            log.add(0.1 * i, np.zeros(3), cast(two_rooms(), CELL, np.array([1.5, 2.0]), log.angles, 8.0))
            answer = pilot.answer()  # it would wait for ever if the pilot kept something back
            assert not answer.finished
            assert np.abs(answer.pose).max() < 0.1
    assert np.abs(answer.speed).max() > 0.2


def floor_file(path, occupied):
    pixels = np.where(occupied[::-1], 0, 254).astype(np.uint8)
    path.write_bytes(b"P5\n%d %d\n255\n" % pixels.shape[::-1] + pixels.tobytes())
    return path


@needs_pilot
def test_the_simulated_camera_finds_who_is_ahead(tmp_path):
    person = Body(3.0, 2.0, 0.5, "lying")
    write_people(tmp_path / "people.txt", [person])
    with SimulatedCamera(floor_file(tmp_path / "floor.pgm", two_rooms()), tmp_path / "people.txt", seed=3) as camera:
        ahead = [camera.look(np.array([0.8 + 0.1 * i, 2.0, 0.0])) for i in range(8)]
        behind = camera.look(np.array([1.0, 2.0, math.pi]))
    assert behind.people == []
    assert np.allclose(behind.obstacles[:, 0], 0.9, atol=0.15)  # there is only the wall, 0.9 m ahead
    found = [
        (s.points.mean(axis=0) + (0.8 + 0.1 * i, 2.0), s.score) for i, shot in enumerate(ahead) for s in shot.people
    ]
    scores = [score for place, score in found if math.dist(place, (person.x, person.y)) < 0.5]
    assert len(scores) >= 4
    assert 0.15 <= min(scores) <= max(scores) <= 1.0
    for i, shot in enumerate(ahead):  # found or not, something lies there
        assert (person.away(shot.obstacles + (0.8 + 0.1 * i, 2.0)) < 0.2).sum() > 20


@needs_pilot
def test_a_robot_with_a_camera_finds_a_person_and_keeps_away(tmp_path):
    occupied, pose = two_rooms(), np.array([1.0, 1.0, 0.0])
    person = Body(6.5, 3.0, 1.5, "lying")
    write_people(tmp_path / "people.txt", [person])
    floor = floor_file(tmp_path / "floor.pgm", occupied)
    body, found = person.points(0.1), 0
    with (
        SimulatedCamera(floor, tmp_path / "people.txt", seed=1) as camera,
        Pilot("--front", "0.3", "--side", "0.2", "--camera") as pilot,
        DriveLog(tmp_path / "drive", rays=180, sensor=(0.0, 0.0), reader=pilot) as log,
    ):
        for i in range(3000):
            if i % 2 == 0:
                log.picture(camera.look(pose))
            log.add(0.1 * i, pose - (1.0, 1.0, 0.0), cast(occupied, CELL, pose[:2], log.angles + pose[2], 8.0))
            answer = pilot.answer()
            found = max(found, answer.people)
            if answer.finished:
                break
            forward, left, turn = answer.speed
            c, s = math.cos(pose[2] + 0.05 * turn), math.sin(pose[2] + 0.05 * turn)
            pose += 0.1 * np.array([c * forward - s * left, s * forward + c * left, turn])
            seen = np.abs((body - pose[:2]) @ np.array([[c, -s], [s, c]]))
            assert not ((seen[:, 0] < 0.3) & (seen[:, 1] < 0.2)).any()
    assert answer.finished
    assert found >= 1


@needs_pilot
def test_a_robot_sees_both_rooms_and_comes_back(tmp_path):
    """The robot does as it is told, exactly. Its odometry and its laser have errors, and it does not know its start."""
    occupied, start = two_rooms(), np.array([1.0, 1.0, 0.5])
    pose = start.copy()
    film = tmp_path / "film"
    film.mkdir()
    options = ("--front", "0.3", "--side", "0.2", "--sideways", "0", "--film", str(film))
    farthest = 0.0
    with Pilot(*options) as pilot, DriveLog(tmp_path / "drive", rays=180, sensor=(0.0, 0.0), reader=pilot) as log:
        for i in range(1500):
            own = np.append(from_start(start, pose[:2]), pose[2] - start[2])
            log.add(0.1 * i, own, cast(occupied, CELL, pose[:2], log.angles + pose[2], 8.0))
            answer = pilot.answer()
            if answer.finished:
                break
            forward, left, turn = answer.speed
            c, s = math.cos(pose[2] + 0.05 * turn), math.sin(pose[2] + 0.05 * turn)
            pose += 0.1 * np.array([c * forward - s * left, s * forward + c * left, turn])
            assert not occupied[int(pose[1] / CELL), int(pose[0] / CELL)]
            farthest = max(farthest, pose[0])
    assert answer.finished
    assert answer.given_up == 0
    assert farthest > 4.0  # it had to look into the other room
    assert np.hypot(*(pose - start)[:2]) < 0.5
    assert np.hypot(*(to_floor(start, answer.pose[:2]) - pose[:2])) < 0.1  # the SLAM was not lost
    assert len(list(film.glob("*.pgm"))) == len(list(film.glob("*.txt"))) > 5
    np.savetxt(film / "start.pose", start)
    seen, whole = area_seen(film, occupied, CELL, 0.35)
    assert whole == pytest.approx(2 * 3.4**2, abs=1.0)
    assert seen > 0.99 * whole


def told(tmp_path, pose: list[float], *options: str, scans: int = 1) -> tuple[np.ndarray, bool]:
    """What a robot is told that stands at ``pose`` in the two rooms: how fast to go, and whether it is done."""
    pose = np.array(pose)
    with Pilot(*options) as pilot, DriveLog(tmp_path / "drive", sensor=(0.0, 0.0), reader=pilot) as log:
        for i in range(scans):
            log.add(0.1 * i, np.zeros(3), cast(two_rooms(), CELL, pose[:2], log.angles + pose[2], 8.0))
            answer = pilot.answer()
    return answer.speed, answer.finished


@needs_pilot
def test_the_pilot_knows_how_fast_its_robot_is(tmp_path):
    towards_the_door, away_from_it = [2.1, 2.0, 0.0], [2.1, 2.0, math.pi]
    assert told(tmp_path, towards_the_door)[0][0] == 0.5
    assert told(tmp_path, towards_the_door, "--speed", "0.3")[0][0] == 0.3
    assert abs(told(tmp_path, away_from_it)[0][2]) == 1.0
    assert abs(told(tmp_path, away_from_it, "--turn-rate", "0.7")[0][2]) == 0.7


@needs_pilot
def test_the_pilot_knows_how_large_its_robot_is(tmp_path):
    # The door is 1.2 m wide. For a robot that needs more there is nothing left to see.
    before_the_door = [3.6, 2.0, 0.0]
    assert not told(tmp_path, before_the_door)[1]
    assert told(tmp_path, before_the_door, "--narrow", "0.7")[1]
    # a long and slim one goes on, a short and broad one is at the wall
    assert told(tmp_path, before_the_door, "--front", "0.7", "--side", "0.3")[0][0] > 0.3
    assert told(tmp_path, before_the_door, "--front", "0.47", "--side", "0.7")[0][0] < 0.1


def not_searched(tmp_path, *options: str) -> float:
    """The robot walks 1.5 m into the first room. How much of a line 1.6 m to its left has it not searched [m]?"""
    with (
        Pilot(*options, "--film", str(tmp_path)) as pilot,
        DriveLog(tmp_path / "drive", rays=180, sensor=(0.0, 0.0), reader=pilot) as log,
    ):
        for i in range(31):
            ahead = np.array([0.05 * i, 0.0, 0.0])
            log.picture(Shot([], np.zeros((0, 2))))
            log.add(0.1 * i, ahead, cast(two_rooms(), CELL, ahead[:2] + (1.0, 2.0), log.angles, 8.0))
            pilot.answer()
    image, moment = read_moment(max(tmp_path.glob("*.txt")))
    bottom = moment["corner"][0][0][1]
    return MAP_CELL * np.sum(image[::-1][int((1.6 - bottom) / MAP_CELL)] == NOT_SEARCHED)


@needs_pilot
@pytest.mark.parametrize(
    "options, farther",
    [
        (("--camera", "--camera-ahead", "0.9"), 0.5),
        (("--camera-ahead", "0.9", "--camera"), 0.5),
        (("--camera", "--camera-ahead", "-0.1"), -0.5),
    ],
)
def test_the_pilot_knows_how_far_ahead_the_camera_of_its_robot_is(tmp_path, options, farther):
    assert not_searched(tmp_path, *options) - not_searched(tmp_path, "--camera") == pytest.approx(farther, abs=0.11)


@needs_pilot
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_robot_with_legs_steps_away_from_a_wall(tmp_path, side):
    """It stands in a corner, 3 cm from both walls, and the way leads off to the other side."""
    corner = [4.1 - 0.57, 2.1 + side * (2.0 - 0.39), 0.0]
    legs = ("--front", "0.54", "--side", "0.36", "--sideways", "0.2")
    forward, left, _ = told(tmp_path, corner, *legs, scans=40)[0]
    assert left * side < -0.1
    assert forward <= 0.0


@needs_pilot
def test_of_a_film_only_some_pictures_and_the_last_one_are_written(tmp_path):
    occupied, pose = two_rooms(), np.array([1.5, 2.0, 0.0])
    options = ("--film", str(tmp_path), "--every", "4")
    with Pilot(*options) as pilot, DriveLog(tmp_path / "drive", rays=180, sensor=(0.0, 0.0), reader=pilot) as log:
        for i in range(75):  # it plans at second 0, 1, 2, ... 7
            log.add(0.1 * i, np.zeros(3), cast(occupied, CELL, pose[:2], log.angles, 8.0))
            pilot.answer()
    assert sorted(path.stem for path in tmp_path.glob("*.pgm")) == ["000000", "000004", "000007"]
    # it looks through the door into the other half, but does not see all of it
    np.savetxt(tmp_path / "start.pose", pose)
    seen, whole = area_seen(tmp_path, occupied, CELL, 0.35)
    assert 0.6 * whole < seen < 0.95 * whole
    seen, half = area_seen(tmp_path, occupied, CELL, 0.65)  # so wide a robot cannot get there
    assert seen > 0.99 * half
    assert half < 0.5 * whole


@pytest.mark.parametrize("yaw", [0.0, 0.8, -2.5])
def test_the_area_seen_is_right_for_a_robot_that_started_turned(tmp_path, yaw):
    """A hall of 10 m x 6 m with a closed wall at x = 3 m. The robot started at (4, 1.5), and has seen everything up to
    x = 7 m, but its camera has only searched the floor up to x = 5 m."""
    occupied = np.zeros((60, 100), dtype=bool)
    occupied[[0, -1]] = occupied[:, [0, 30, -1]] = True
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = np.meshgrid(-12.0 + 0.05 * np.arange(480) + 0.025, -11.0 + 0.05 * np.arange(440) + 0.025)
    x = 4.0 + c * x - s * y  # where the cells of its own map are in the hall
    pixels = np.select([x < 5.0, x < 7.0], [254, 230], 205).astype(np.uint8)[::-1]
    (tmp_path / "000007.pgm").write_bytes(b"P5\n480 440\n255\n" + pixels.tobytes())
    (tmp_path / "000007.txt").write_text("corner -12 -11\n")
    np.savetxt(tmp_path / "start.pose", [4.0, 1.5, yaw])
    seen, whole = area_seen(tmp_path, occupied, CELL, 0.35)
    assert whole == pytest.approx(6.2 * 5.2)  # the room it is in, without the outer 40 cm
    assert seen == pytest.approx(3.6 * 5.2, rel=0.01)


@needs_pilot
@pytest.mark.parametrize("options", [("--nonsense",), ("--front", "0,54"), ("--sideways", "0,2"), ("--speed", "-1")])
def test_a_mistake_in_the_options_is_told(options):
    with pytest.raises(RuntimeError, match="usage"), Pilot(*options) as pilot:
        pilot.answer()


@needs_pilot
def test_a_mistake_in_the_log_is_told():
    with pytest.raises(RuntimeError, match="7 numbers"), Pilot() as pilot:
        pilot.write("this is no laser log\n")
        pilot.flush()
        pilot.answer()
    # without some of its rays the robot would be blind on that side
    with pytest.raises(RuntimeError, match="not complete"), Pilot() as pilot:
        pilot.write(
            "-3.14 0.0628 0.1 8 0 0 0\n0.0 0 0 0"
            + 100 * " 2.0"
            + "\n0.1 0 0 0"
            + 60 * " 2.0"
            + " -"
            + 39 * " 2.0"
            + "\n"
        )
        pilot.flush()
        pilot.answer()
        pilot.answer()
