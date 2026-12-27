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


def stands_when_told_little(told: np.ndarray) -> np.ndarray:
    return np.where(np.abs(told) < 0.3, 0.0, told)


def test_the_speed_control_moves_a_robot_that_ignores_small_speeds():
    wanted = [-0.05, 0.05, 0.1]
    assert walk(lambda wanted, _: wanted, wanted, 20.0, stands_when_told_little).tolist() == [0.0, 0.0, 0.0]
    walked = walk(SpeedControl(1, 0.1), wanted, 20.0, stands_when_told_little)
    assert walked == pytest.approx([-1.0, 1.0, 2.0], abs=0.2)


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
    assert told[1, 0] > 0.8


def test_to_stand_is_to_stand():
    control = SpeedControl(1, 0.1)
    walk(control, [0.5, 0.5, 0.5], 1.0, lambda told: 0.0 * told)  # it could not move, and is behind
    assert control(np.zeros((1, 3)), np.zeros((1, 3))).tolist() == [[0.0, 0.0, 0.0]]


def test_a_robot_that_was_held_does_not_run_off():
    control = SpeedControl(1, 0.1)
    walk(control, [0.2, 0.0, 0.0], 60.0, lambda told: 0.0 * told)
    walked = walk(control, [0.2, 0.0, 0.0], 5.0, lambda told: told)
    assert 1.0 <= walked[0] < 1.2
