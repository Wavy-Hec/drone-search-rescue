"""The floors as boxes for the simulator, and the tasks of the training."""

from __future__ import annotations

import numpy as np
import pytest

from indoor_sar.building import block_of_floors, boxes, floor_corners
from indoor_sar.frontier import distance_field
from indoor_sar.goals import plan_goals, way_to
from indoor_sar.standin import make_floor


@pytest.mark.parametrize("seed", [0, 3, 200])
def test_the_boxes_cover_every_occupied_cell_once(seed):
    occupied, _ = make_floor(seed)
    count = np.zeros(occupied.shape, dtype=int)
    for x0, y0, x1, y1 in boxes(occupied):
        count[y0:y1, x0:x1] += 1
    np.testing.assert_array_equal(count, occupied.astype(int))
    assert len(boxes(occupied)) < occupied.sum() / 10


def test_a_wall_is_one_box_and_an_empty_floor_none():
    wall = np.zeros((20, 30), dtype=bool)
    wall[4:6, 3:28] = True
    np.testing.assert_array_equal(boxes(wall), [[3, 4, 28, 6]])
    assert boxes(np.zeros((5, 5), dtype=bool)).shape == (0, 4)


def test_floors_stand_side_by_side_and_are_closed():
    grid = block_of_floors([5, 6, 7], columns=2)
    assert grid.shape == (240, 240)
    for seed, (x, y) in zip([5, 6, 7], [(0, 0), (120, 0), (0, 120)], strict=True):
        np.testing.assert_array_equal(grid[y : y + 120, x : x + 120], make_floor(seed, (12.0, 12.0))[0])
    assert grid[120:, 120:].all()  # no floor here: solid
    np.testing.assert_array_equal(floor_corners(3, 2, (12.0, 12.0)), [[0, 0], [12, 0], [0, 12]])
    inside = np.argwhere(~grid[:120, :120])[0]
    reachable = np.isfinite(distance_field(~grid, tuple(inside)))
    assert not reachable[:, 120:].any() and not reachable[120:, :].any()


@pytest.fixture(scope="module")
def plan():
    return plan_goals([5, 6, 7], columns=2, per_floor=4, starts=20)


def test_starts_and_goals_keep_clear_of_the_walls(plan):
    grid = block_of_floors([5, 6, 7], columns=2)
    walls = (np.argwhere(grid) + 0.5)[:, ::-1] * 0.1
    assert plan.goals.shape == (12, 2) and plan.starts.shape == (12, 20, 2)
    for places, gap in ((plan.goals, 0.55), (plan.starts.reshape(-1, 2), 0.75)):
        assert min(np.hypot(*(walls - place).T).min() for place in places) > gap - 1e-9


def test_the_way_goes_around_the_walls(plan):
    detour = 0.0
    for goal, starts, way, corner in zip(plan.goals, plan.starts, plan.way, plan.corners, strict=True):
        ix, iy = ((starts - corner) / 0.1).astype(int).T
        length, straight = way[iy, ix], np.hypot(*(starts - goal).T)
        assert (length >= 2.0 - 1e-5).all() and (length <= 8.0 + 1e-5).all()
        assert (length >= straight - 1e-4).all()  # never shorter than the straight line
        detour = max(detour, (length / straight).max())
    assert detour > 1.5


def test_the_way_from_beside_a_wall_leads_over_the_free_floor():
    passable = np.zeros((10, 30), dtype=bool)
    passable[5, 2:28] = True  # a lane
    way = way_to((5, 2), passable, 0.1)
    assert way[5, 12] == pytest.approx(1.0)
    assert way[8, 12] == pytest.approx(1.3)  # 0.3 m to the lane, then along it
