"""People on the random floors."""

import math
import sys

import numpy as np
import pytest

from indoor_sar.people import SIZES, Body, count_found, place_people, read_people, write_people
from indoor_sar.standin import make_floor
from make_floor import main as make_floor_main


@pytest.mark.parametrize("seed", range(200, 212))
def test_people_lie_on_free_floor_and_not_on_each_other(seed):
    occupied, start = make_floor(seed)
    people = place_people(seed, occupied, start)
    assert 3 <= len(people) <= 6
    assert people == place_people(seed, occupied, start)
    for i, body in enumerate(people):
        points = body.points(0.05)
        cells = np.floor(points / 0.1).astype(int)
        assert not occupied[cells[:, 1], cells[:, 0]].any()
        assert math.hypot(body.x - 1.25, body.y - 1.25) > 1.8  # nobody lies where the robot starts
        for other in people[:i]:
            assert np.linalg.norm(points[:, None] - other.points(0.05), axis=2).min() > 0.1


def test_some_people_lie_close_together():
    nearest = []
    for seed in range(200, 240):
        people = place_people(seed, *make_floor(seed))
        nearest += [math.dist((a.x, a.y), (b.x, b.y)) for i, a in enumerate(people) for b in people[:i]]
    assert min(nearest) < 1.3


def test_as_many_people_as_wanted():
    occupied, start = make_floor(200)
    assert len(place_people(200, occupied, start, number=9)) == 9
    assert place_people(200, occupied, start, number=0) == []


def test_a_floor_without_room_has_nobody():
    occupied = np.ones((40, 40), dtype=bool)
    occupied[10:15, 10:15] = False
    assert place_people(1, occupied, (12, 12), number=3) == []


def test_points_cover_a_body():
    body = Body(2.0, 3.0, math.pi / 2, "lying")
    length, width, _ = SIZES["lying"]
    points = body.points(0.05)
    assert points[:, 1].max() == pytest.approx(3.0 + length / 2)
    assert points[:, 0].min() == pytest.approx(2.0 - width / 2)


def test_a_place_is_on_somebody_or_beside_them():
    body = Body(2.0, 3.0, math.pi / 2, "lying")  # from y = 2.175 to 3.825, and x = 1.675 to 2.325
    away = body.away(np.array([[2.0, 3.8], [2.0, 4.025], [2.425, 3.0], [1.7, 3.0]]))
    assert away == pytest.approx([-0.025, 0.2, 0.1, -0.025])


def test_every_entry_counts_for_one_person():
    people = [Body(2.0, 3.0, 0.0, "lying"), Body(2.0, 4.0, 0.0, "lying"), Body(9.0, 1.0, 0.0, "sitting")]
    assert count_found(np.array([[2.1, 3.1], [2.0, 3.9], [5.0, 5.0]]), people) == 2
    assert count_found(np.array([[2.1, 3.1], [2.0, 3.2]]), people[:1]) == 1  # the same person twice
    assert count_found(np.zeros((0, 2)), people) == 0


def test_the_simulated_camera_reads_one_line_for_everybody(tmp_path):
    write_people(tmp_path / "people.txt", [Body(2.0, 3.5, math.pi / 2, "lying"), Body(1.0, 1.0, 0.0, "sitting")])
    rows = np.loadtxt(tmp_path / "people.txt")
    assert rows == pytest.approx(np.array([[2.0, 3.5, 90.0, *SIZES["lying"]], [1.0, 1.0, 0.0, *SIZES["sitting"]]]))
    lying, sitting = read_people(tmp_path / "people.txt")
    assert (lying.x, lying.y, lying.pose) == (2.0, 3.5, "lying")
    assert lying.yaw == pytest.approx(math.pi / 2, abs=1e-4)
    assert sitting == Body(1.0, 1.0, 0.0, "sitting")


def test_a_file_without_people_is_read_as_nobody(tmp_path):
    write_people(tmp_path / "people.txt", [])
    assert read_people(tmp_path / "people.txt") == []


def test_a_floor_plan_comes_with_its_people(tmp_path, monkeypatch):
    floor, people = tmp_path / "floor.pgm", tmp_path / "people.txt"
    monkeypatch.setattr(sys, "argv", ["make_floor", "--seed", "204", "--out", str(floor), "--people", str(people)])
    make_floor_main()
    assert floor.read_bytes().startswith(b"P5\n240 160\n255\n")
    assert len(np.loadtxt(people, ndmin=2)) == len(place_people(204, *make_floor(204)))
