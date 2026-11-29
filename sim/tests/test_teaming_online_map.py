"""The robot's own map and the traversability that follows it.

* the hits of a cell: count, lowest, highest and mean height; misses, hits off the grid and hits out of range are
  dropped;
* obstacles: higher than the threshold above the drone's ground, or above the cell's own lowest hit where the drone
  map knows nothing; a cell counts once it has enough hits;
* the robot's view takes precedence where it has seen a cell, in the obstacles and, where the two disagree, in the
  elevation; the drone's map stays elsewhere.

numpy + scipy only (``python tests/test_teaming_online_map.py`` or under pytest).
"""

from __future__ import annotations

import numpy as np
from _runner import main_for


def _raises_value_error(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def _map(**kwargs):
    from drone_lab.mapping import GridSpec
    from drone_lab.teaming.online_map import RobotMap, RobotMapCfg

    grid = GridSpec(0.0, 0.0, 1.0, 4, 3)  # cells of 1 m: cell (iy, ix) spans [ix, ix + 1) x [iy, iy + 1)
    prior = np.zeros(grid.shape)
    prior[2, 3] = np.nan  # the drone did not see this cell
    return RobotMap(grid, prior, cfg=RobotMapCfg(**kwargs)), grid


def test_hits_are_binned_per_cell():
    rmap, grid = _map(min_hits=1, max_range_m=100.0)
    touched = rmap.add_hits(
        np.array(
            [
                [0.5, 0.5, 0.1],
                [0.2, 0.9, -0.1],
                [0.7, 0.1, 0.3],  # three hits in cell (0, 0)
                [3.5, 2.5, 1.0],  # one in (2, 3)
                [np.inf, np.inf, np.inf],  # a miss
                [np.nan, 1.0, 0.0],
                [-0.5, 0.5, 0.0],  # off the grid
                [4.5, 0.5, 0.0],
            ]
        )
    )
    assert touched.tolist() == [0, 2 * 4 + 3] and rmap.num_hits == 4
    assert rmap.count[0, 0] == 3 and rmap.count[2, 3] == 1 and rmap.count.sum() == 4
    assert np.isclose(rmap.z_min[0, 0], -0.1) and np.isclose(rmap.z_max[0, 0], 0.3)
    assert np.isclose(rmap.z_sum[0, 0] / rmap.count[0, 0], 0.1)
    assert np.isinf(rmap.z_min[1, 1]) and rmap.z_min[1, 1] > 0 and rmap.z_max[1, 1] < 0  # no hits: +inf / -inf
    # a second batch adds to the first
    rmap.add_hits(np.array([[0.5, 0.5, 0.5]]))
    assert rmap.count[0, 0] == 4 and np.isclose(rmap.z_max[0, 0], 0.5) and np.isclose(rmap.z_min[0, 0], -0.1)
    assert rmap.add_hits(np.zeros((0, 3))).size == 0

    # the range limit counts horizontally from the sensor
    near, _ = _map(min_hits=1, max_range_m=1.5)
    near.add_hits(np.array([[0.5, 0.5, 5.0], [2.5, 0.5, 0.0], [1.5, 1.5, 0.0]]), origin_xy=(0.5, 0.5))
    assert near.count[0, 0] == 1 and near.count[0, 2] == 0 and near.count[1, 1] == 1  # 0, 2 and 1.41 m away


def test_obstacles_stand_above_the_ground():
    rmap, _ = _map(min_hits=2, obstacle_height_m=0.2, max_range_m=100.0)
    rmap.add_hits(
        np.array(
            [
                [0.5, 0.5, 0.0],
                [0.6, 0.5, 0.25],  # (0, 0): 0.25 m above the drone's ground, two hits
                [1.5, 0.5, 0.2],
                [1.6, 0.5, 0.2],  # (0, 1): exactly at the threshold: not an obstacle
                [2.5, 0.5, 0.9],  # (0, 2): tall, but a single hit
                [3.5, 2.5, 1.0],
                [3.6, 2.5, 1.15],  # (2, 3): the drone saw nothing; 0.15 m between the lowest and the highest hit
                [0.5, 2.5, 0.5],
                [0.6, 2.5, 0.5],  # (2, 0): a flat box top 0.5 m up, nothing lower in the cell
            ]
        )
    )
    obstacles = rmap.robot_obstacles()
    assert obstacles[0, 0] and not obstacles[0, 1] and not obstacles[0, 2]
    assert not obstacles[2, 3]  # no drone ground there: measured from the cell's own lowest hit
    assert obstacles[2, 0]  # measured from the drone's ground
    rmap.add_hits(np.array([[3.4, 2.4, 1.3], [2.6, 0.5, 0.9]]))
    obstacles = rmap.robot_obstacles()
    assert obstacles[2, 3] and obstacles[0, 2]  # 0.3 m above the cell's lowest hit; the tall cell has 2 hits now
    assert rmap.seen.sum() == 5


def test_the_robots_view_takes_precedence_where_it_has_seen():
    from drone_lab.mapping import GridSpec
    from drone_lab.teaming.online_map import RobotMap, RobotMapCfg

    grid = GridSpec(0.0, 0.0, 1.0, 4, 2)
    prior = np.full(grid.shape, 1.0)
    prior[1, 3] = np.nan
    drone_obstacles = np.zeros(grid.shape, dtype=bool)
    drone_obstacles[0, 1] = drone_obstacles[0, 2] = True  # the surface map closed two cells
    rmap = RobotMap(grid, prior, drone_obstacles, RobotMapCfg(min_hits=2, obstacle_height_m=0.2, max_range_m=100.0))
    rmap.add_hits(
        np.array(
            [
                [0.5, 0.5, 1.1],
                [0.5, 0.6, 1.2],  # (0, 0): open ground, 0.15 m higher than the drone saw
                [1.5, 0.5, 1.0],
                [1.5, 0.6, 1.05],  # (0, 1): the surface map's obstacle, seen open, 2.5 cm off the drone's height
                [0.5, 1.5, 1.0],
                [0.5, 1.6, 1.9],  # (1, 0): something 0.9 m tall the drone did not have
                [3.5, 1.5, 2.0],
                [3.5, 1.6, 2.6],  # (1, 3): unknown to the drone, an object on ground at 2.0 m
            ]
        )
    )
    z = rmap.elevation()
    # open ground: the robot's mean where it disagrees with the drone (by more than 0.1 m), else the drone's height
    assert np.isclose(z[0, 0], 1.15) and z[0, 1] == 1.0
    assert z[1, 0] == 1.0  # an obstacle cell keeps the drone's ground
    assert z[1, 3] == 2.0  # ... or, where the drone saw nothing, the lowest hit
    assert z[0, 2] == 1.0 and z[1, 1] == 1.0  # unseen: the drone's
    ob = rmap.obstacles()
    assert ob.tolist() == [[False, False, True, False], [True, False, False, True]]  # (0, 2) unseen: still closed
    assert rmap.cleared_cells().tolist() == [[False, True, False, False], [False] * 4]
    open_cells = ~drone_obstacles & np.isfinite(prior)
    assert rmap.found_cells(open_cells).tolist() == [[False] * 4, [True, False, False, False]]

    # a stricter threshold takes the robot's height there too
    strict = RobotMap(
        grid, prior, drone_obstacles, RobotMapCfg(min_hits=2, max_range_m=100.0, height_disagreement_m=0.02)
    )
    strict.add_hits(np.array([[1.5, 0.5, 1.0], [1.5, 0.6, 1.05]]))
    assert np.isclose(strict.elevation()[0, 1], 1.025)

    # one hit is not enough to overrule the drone
    single = RobotMap(grid, prior, drone_obstacles, RobotMapCfg(min_hits=2, max_range_m=100.0))
    single.add_hits(np.array([[1.5, 0.5, 1.0], [0.5, 1.5, 3.0]]))
    assert np.array_equal(single.obstacles(), drone_obstacles) and np.array_equal(single.elevation(), prior, True)

    # inputs are checked
    assert _raises_value_error(RobotMap, grid, prior[:, :3])
    assert _raises_value_error(RobotMap, grid, prior, drone_obstacles.astype(float))


if __name__ == "__main__":
    main_for(globals(), "test_teaming_online_map")
