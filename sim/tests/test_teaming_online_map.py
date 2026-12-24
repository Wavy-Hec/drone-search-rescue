"""The robot's own map: hits per cell, obstacles, and whose view of a cell counts."""

from __future__ import annotations

import numpy as np
import pytest

from drone_lab.mapping import GridSpec
from drone_lab.teaming.online_map import RobotMap, RobotMapCfg


def _map(**cfg):
    """Cells of 1 m: (iy, ix) starts at x = ix, y = iy. The drone saw flat ground, and nothing in cell (2, 3)."""
    grid = GridSpec(0.0, 0.0, 1.0, 4, 3)
    elevation = np.zeros(grid.shape)
    elevation[2, 3] = np.nan
    return RobotMap(grid, elevation, cfg=RobotMapCfg(**cfg))


def test_hits_are_binned_per_cell():
    rmap = _map(min_hits=1)
    in_first_cell = [[0.5, 0.5, 0.1], [0.2, 0.9, -0.1], [0.7, 0.1, 0.3]]
    in_last_cell = [[3.5, 2.5, 1.0]]
    misses = [[np.inf, np.inf, np.inf], [np.nan, 1.0, 0.0]]
    off_the_grid = [[-0.5, 0.5, 0.0], [4.5, 0.5, 0.0]]
    touched = rmap.add_hits(np.array(in_first_cell + in_last_cell + misses + off_the_grid))
    assert touched.tolist() == [0, 2 * 4 + 3] and rmap.num_hits == 4
    assert rmap.count[0, 0] == 3 and rmap.count[2, 3] == 1 and rmap.count.sum() == 4
    assert np.isclose(rmap.z_min[0, 0], -0.1) and np.isclose(rmap.z_max[0, 0], 0.3)
    assert np.isclose(rmap.z_sum[0, 0] / rmap.count[0, 0], 0.1)
    assert rmap.z_min[1, 1] == np.inf and rmap.z_max[1, 1] == -np.inf

    rmap.add_hits(np.array([[0.5, 0.5, 0.5]]))
    assert rmap.count[0, 0] == 4 and np.isclose(rmap.z_max[0, 0], 0.5) and np.isclose(rmap.z_min[0, 0], -0.1)
    assert rmap.add_hits(np.zeros((0, 3))).size == 0


def test_far_hits_are_dropped():
    rmap = _map(min_hits=1, max_range_m=1.5)
    # 0, 2 and 1.41 m away; the height does not count
    rmap.add_hits(np.array([[0.5, 0.5, 5.0], [2.5, 0.5, 0.0], [1.5, 1.5, 0.0]]), origin_xy=(0.5, 0.5))
    assert rmap.count[0, 0] == 1 and rmap.count[0, 2] == 0 and rmap.count[1, 1] == 1


def test_obstacles_stand_above_the_ground():
    rmap = _map(min_hits=2, obstacle_height_m=0.2)
    rmap.add_hits(
        np.array(
            [
                [0.5, 0.5, 0.0],
                [0.6, 0.5, 0.25],  # (0, 0): 0.25 m tall
                [1.5, 0.5, 0.2],
                [1.6, 0.5, 0.2],  # (0, 1): exactly the threshold
                [2.5, 0.5, 0.9],  # (0, 2): tall, but hit once
                [3.5, 2.5, 1.0],
                [3.6, 2.5, 1.15],  # (2, 3): unknown to the drone, 0.15 m between the hits
                [0.5, 2.5, 0.5],
                [0.6, 2.5, 0.5],  # (2, 0): the flat top of a box, no hit on the ground
            ]
        )
    )
    assert np.argwhere(rmap.robot_obstacles()).tolist() == [[0, 0], [2, 0]]
    rmap.add_hits(np.array([[3.4, 2.4, 1.3], [2.6, 0.5, 0.9]]))  # now 0.3 m between the hits, and a second hit
    assert np.argwhere(rmap.robot_obstacles()).tolist() == [[0, 0], [0, 2], [2, 0], [2, 3]]
    assert rmap.seen.sum() == 5


def test_the_robots_view_counts_where_it_has_seen_a_cell():
    grid = GridSpec(0.0, 0.0, 1.0, 4, 2)
    elevation = np.full(grid.shape, 1.0)
    elevation[1, 3] = np.nan
    drone_obstacles = np.zeros(grid.shape, dtype=bool)
    drone_obstacles[0, 1:3] = True
    rmap = RobotMap(grid, elevation, drone_obstacles, RobotMapCfg(min_hits=2, obstacle_height_m=0.2))
    rmap.add_hits(
        np.array(
            [
                [0.5, 0.5, 1.1],
                [0.5, 0.6, 1.2],  # (0, 0): open, 0.15 m higher than on the drone's map
                [1.5, 0.5, 1.0],
                [1.5, 0.6, 1.05],  # (0, 1): the drone's obstacle, seen open, 2.5 cm off its height
                [0.5, 1.5, 1.0],
                [0.5, 1.6, 1.9],  # (1, 0): something 0.9 m tall that the drone's map does not have
                [3.5, 1.5, 2.0],
                [3.5, 1.6, 2.6],  # (1, 3): unknown to the drone, an object on ground at 2 m
            ]
        )
    )
    np.testing.assert_allclose(rmap.elevation(), [[1.15, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0]], rtol=1e-9)
    assert rmap.obstacles().tolist() == [[False, False, True, False], [True, False, False, True]]
    assert rmap.cleared_cells().tolist() == [[False, True, False, False], [False] * 4]
    open_cells = ~drone_obstacles & np.isfinite(elevation)
    assert rmap.found_cells(open_cells).tolist() == [[False] * 4, [True, False, False, False]]

    strict = RobotMap(grid, elevation, drone_obstacles, RobotMapCfg(min_hits=2, height_disagreement_m=0.02))
    strict.add_hits(np.array([[1.5, 0.5, 1.0], [1.5, 0.6, 1.05]]))
    assert np.isclose(strict.elevation()[0, 1], 1.025)

    one_hit = RobotMap(grid, elevation, drone_obstacles, RobotMapCfg(min_hits=2))
    one_hit.add_hits(np.array([[1.5, 0.5, 1.0], [0.5, 1.5, 3.0]]))
    assert np.array_equal(one_hit.obstacles(), drone_obstacles)
    assert np.array_equal(one_hit.elevation(), elevation, equal_nan=True)


def test_inputs_of_another_shape_are_refused():
    grid = GridSpec(0.0, 0.0, 1.0, 4, 2)
    with pytest.raises(ValueError):
        RobotMap(grid, np.zeros((2, 3)))
    with pytest.raises(ValueError):
        RobotMap(grid, np.zeros(grid.shape), np.zeros(grid.shape))
