"""What makes a walking robot go as fast as it is told."""

from __future__ import annotations

import numpy as np
import pytest

from indoor_sar.speed_control import SpeedControl


def walk(control: SpeedControl, wanted: list[float], seconds: float, does) -> np.ndarray:
    """Where a robot is after it was told what ``control`` makes of ``wanted``. ``does``: how fast it really goes."""
    place, speed = np.zeros(3), np.zeros((1, 3))
    for _ in range(round(seconds / 0.1)):
        speed = does(control(np.array([wanted]), speed))
        place += 0.1 * speed[0]
    return place


def test_the_speed_control_does_not_push_a_robot_that_starts():
    """A walking robot needs about 0.3 s until it goes as it is told. More speed in the meantime made it stumble."""
    control, speed, most = SpeedControl(1, 0.1), np.zeros((1, 3)), 0.0
    for _ in range(30):
        told = control(np.array([[0.5, 0.0, 0.6]]), speed)
        speed = speed + (told - speed) * 0.1 / 0.3
        most = np.maximum(most, told[0])
    assert most[0] < 0.65
    assert most[2] < 0.80
    assert speed[0] == pytest.approx([0.5, 0.0, 0.6], abs=0.05)


def test_a_change_of_mind_is_no_jolt():
    """A robot that turned to the right on the spot, and from one moment to the next had to go on and turn to the left,
    fell."""
    control, still = SpeedControl(1, 0.1), np.zeros((1, 3))
    for _ in range(10):
        control(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, -1.0]]))
    told = [control(np.array([[0.5, 0.0, 1.0]]), still)[0] for _ in range(8)]
    assert 0.0 <= told[0][0] <= 0.25 and 0.0 <= told[0][2] <= 0.5
    steps = np.diff(told, axis=0)
    assert steps[:, 0].max() < 0.26 and steps[:, 2].max() < 0.51
    assert told[-1][0] >= 0.5 and told[-1][2] == 1.0


def test_the_robot_may_stop_at_once():
    control = SpeedControl(1, 0.1)
    walk(control, [0.5, 0.0, 1.0], 2.0, lambda told: told)
    slower = control(np.array([[0.2, 0.0, 0.0]]), np.array([[0.5, 0.0, 1.0]]))[0]
    assert slower[0] < 0.25 and abs(slower[2]) < 0.15
    assert control(np.zeros((1, 3)), np.array([[0.2, 0.0, 0.0]])).tolist() == [[0.0, 0.0, 0.0]]


def test_the_speed_control_makes_up_for_a_robot_that_is_too_slow():
    walked = walk(SpeedControl(1, 0.1), [0.5, 0.0, 0.0], 20.0, lambda told: 0.8 * told)
    assert walked[0] == pytest.approx(10.0, abs=0.3)


def test_the_speed_control_brings_back_a_robot_that_drifts_to_the_side():
    _, left, _ = walk(SpeedControl(1, 0.1), [0.5, 0.0, 0.0], 20.0, lambda told: told + [0.0, 0.1, 0.0])
    assert abs(left) < 0.1  # it would be 2 m


def test_the_speed_control_never_asks_for_more_than_the_policy_has_learned():
    control = SpeedControl(1, 0.1)
    for wanted in ([0.5, 0.0, 1.0], [-0.8, 0.9, -1.0]):
        for _ in range(100):  # it is told so for a while, and does not move
            told = control(np.array([wanted]), np.zeros((1, 3)))
            assert np.abs(told).max() <= 1.0
        assert (np.abs(told[0]) >= np.abs(wanted)).all()


def test_the_speed_control_keeps_the_robots_apart():
    control, standing, walking = SpeedControl(2, 0.1), np.zeros(3), np.array([0.5, 0.0, 0.0])
    for _ in range(10):  # neither moves, but only one is told to
        told = control(np.stack([standing, walking]), np.zeros((2, 3)))
    assert told[0].tolist() == [0.0, 0.0, 0.0]
    assert told[1, 0] > 0.6


def test_the_speed_control_never_asks_for_hardly_anything():
    """The policy cannot tell a very small speed from none. So it is told to walk or to stand, and nothing between."""
    control, told, walked = SpeedControl(1, 0.1), [], 0.0
    for _ in range(200):
        told.append(control(np.array([[0.05, 0.0, 0.0]]), np.array([[walked, 0.0, 0.0]]))[0, 0])
        walked = told[-1]
    assert min(told) >= 0.0
    assert not any(0.0 < abs(t) < 0.12 for t in told)
    assert np.mean(told) == pytest.approx(0.05, abs=0.01)  # it goes in steps, but as fast as wanted on average


def test_to_stand_is_to_stand():
    control = SpeedControl(1, 0.1)
    walk(control, [0.5, 0.5, 0.5], 1.0, lambda told: 0.0 * told)  # it could not move, and is behind
    assert control(np.zeros((1, 3)), np.zeros((1, 3))).tolist() == [[0.0, 0.0, 0.0]]


def test_a_robot_that_was_held_does_not_run_off():
    control = SpeedControl(1, 0.1)
    walk(control, [0.2, 0.0, 0.0], 60.0, lambda told: 0.0 * told)
    walked = walk(control, [0.2, 0.0, 0.0], 5.0, lambda told: told)
    assert 1.0 <= walked[0] < 1.2
