"""The climb limit: ground the robot may walk down but not up.

The maps have a limit of 12 deg and ramps of 20 deg. Going up such a ramp diagonally still rises at 14.4 deg.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from _planning import grid_of
from drone_lab.teaming.planner import astar, no_climb_masks, plan_path, reachable_cells, reachable_mask
from drone_lab.teaming.polyline import path_cost, steps
from drone_lab.teaming.replan import route_cost_profile
from drone_lab.teaming.robots import ROBOTS
from drone_lab.teaming.tour import held_karp_order, nearest_neighbour_order, plan_tour
from drone_lab.teaming.traversability import TraversabilityCfg, compute_traversability

STEEP = math.tan(math.radians(20.0))
GENTLE = math.tan(math.radians(10.0))


def _map(grid, z, **cfg):
    defaults = dict(
        max_slope_deg=23.0,
        max_climb_deg=12.0,
        max_step_m=0.3,
        max_roughness_m=0.1,
        footprint_radius_m=0.45,
        robot_radius_m=0.3,
        inflation_buffer_m=0.0,
    )
    return compute_traversability(z, grid, TraversabilityCfg(**(defaults | cfg)))


def _ramp_map(**cfg):
    """24 m x 8 m, flat but for a 20 deg ramp up from x = 8 m to x = 12 m."""
    grid, x, _ = grid_of(24.0, 8.0)
    return _map(grid, STEEP * np.clip(x - 8.0, 0.0, 4.0), **cfg)


def _two_lane_map(**cfg):
    """24 m x 16 m: the ramp for y < 8 m, and beside it one of 10 deg up to the same height."""
    grid, x, y = grid_of(24.0, 16.0)
    steep = STEEP * np.clip(x - 8.0, 0.0, 4.0)
    gentle = np.minimum(GENTLE * np.clip(x - 8.0, 0.0, None), 4.0 * STEEP)
    return _map(grid, np.where(y < 8.0, steep, gentle), **cfg)


def _basins_map(basins, **cfg):
    """40 m x 24 m of flat ground with basins ``(x0, y0, x1, y1)`` 1.5 m deep.

    A trench 3 m wide leads down into each from the west, at 20 deg: the robot can walk in but not out.
    """
    grid, x, y = grid_of(40.0, 24.0)
    z = np.zeros(grid.shape)
    for x0, y0, x1, y1 in basins:
        z[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = -1.5
        trench = (np.abs(y - 0.5 * (y0 + y1)) <= 1.5) & (x >= x0 - 6.0) & (x < x0)
        z[trench] = -np.clip(STEEP * (x[trench] - (x0 - 6.0)), 0.0, 1.5)
    return _map(grid, z, **cfg)


BASIN_1 = (20.0, 2.0, 30.0, 10.0)
BASIN_2 = (20.0, 14.0, 30.0, 22.0)


def test_no_climb_limit_by_default():
    assert TraversabilityCfg().max_climb_deg is None
    t = _ramp_map(max_climb_deg=None)
    assert not t.climb_limited and no_climb_masks(t) is None
    assert not t.no_climb(1.0, 0.0).any()
    assert not _ramp_map(max_climb_deg=23.0).climb_limited  # no tighter than the slope limit


def test_only_the_custom_quadruped_has_a_climb_limit():
    custom = ROBOTS["custom"].traversability
    assert custom.max_climb_deg is not None and custom.max_climb_deg < custom.max_slope_deg
    assert ROBOTS["go2"].traversability.max_climb_deg is None


def test_a_ramp_can_be_walked_down_but_not_up():
    t = _ramp_map()
    ramp = (t.slope_deg > 19.0) & np.isfinite(t.cost)
    assert ramp.any()
    s = math.sqrt(0.5)
    for up in ((1.0, 0.0), (s, s), (s, -s)):
        assert t.no_climb(*up)[ramp].all()
    for down_or_across in ((-1.0, 0.0), (-s, s), (0.0, 1.0)):
        assert not t.no_climb(*down_or_across)[ramp].any()

    bottom, top = (2.0, 4.0), (20.0, 4.0)
    up, down = plan_path(t, bottom, top), plan_path(t, top, bottom)
    assert not up.success and up.failure == "unreachable"
    assert down.success and math.isfinite(down.path_cost)
    free = _ramp_map(max_climb_deg=None)
    up, down = plan_path(free, bottom, top), plan_path(free, top, bottom)
    assert up.success and down.success and abs(up.length_m - down.length_m) < 0.5
    assert plan_path(_ramp_map(max_climb_deg=16.0), bottom, top).success  # diagonally


def test_the_route_takes_the_gentle_ramp():
    start, goal = (2.0, 4.0), (22.0, 4.0)
    direct = plan_path(_two_lane_map(max_climb_deg=None, w_slope=0.0), start, goal)
    assert direct.success and direct.path_xy[:, 1].max() < 8.0
    t = _two_lane_map(w_slope=0.0)
    detour = plan_path(t, start, goal)
    assert detour.success and detour.path_xy[:, 1].max() > 8.0
    assert detour.length_m > direct.length_m and math.isfinite(detour.path_cost)
    _, direction = steps(detour.path_xy)
    assert not t.no_climb_at(detour.path_xy[:-1], direction).any()
    assert not t.no_climb_at(detour.path_xy[1:], direction).any()


def test_path_cost_refuses_a_climb_and_allows_the_descent():
    t = _ramp_map()
    up = np.array([[6.0, 4.0], [14.0, 4.0]])
    assert math.isinf(path_cost(t, up))
    assert math.isfinite(path_cost(t, up[::-1]))
    assert math.isfinite(path_cost(_ramp_map(max_climb_deg=None), up))


@pytest.mark.parametrize("make_map", [_ramp_map, _two_lane_map, lambda: _basins_map([BASIN_1])])
def test_reachable_cells_are_those_astar_gets_to(make_map):
    t = make_map()
    masks = no_climb_masks(t)
    cells = np.argwhere(np.isfinite(t.cost))
    rng = np.random.default_rng(3)
    for _ in range(12):
        start = tuple(cells[rng.integers(len(cells))])
        reach = reachable_cells(t.cost, start, masks)
        both_ways = reachable_mask(t.cost, start)
        assert np.array_equal(reachable_cells(t.cost, start), both_ways)
        assert np.all(reach <= both_ways)
        for _ in range(4):
            goal = tuple(cells[rng.integers(len(cells))])
            path, _, _ = astar(t.cost, start, goal, resolution=0.25, no_climb=masks)
            assert (len(path) > 0) == reach[goal], (start, goal)


def test_astar_checks_the_mask_shape():
    with pytest.raises(ValueError, match=r"\(8, 4, 5\)"):
        astar(np.ones((4, 5)), (0, 0), (3, 4), no_climb=np.zeros((4, 4, 5), dtype=bool))


def test_a_climb_on_the_route_counts_as_blocked():
    up = np.column_stack([np.linspace(4.0, 16.0, 49), np.full(49, 4.0)])
    _, blocked = route_cost_profile(_ramp_map(), up)
    assert blocked[(up[:, 0] > 8.5) & (up[:, 0] < 11.5)].all() and not blocked[up[:, 0] < 7.5].any()
    _, blocked_down = route_cost_profile(_ramp_map(), up[::-1])
    _, blocked_without_limit = route_cost_profile(_ramp_map(max_climb_deg=None), up)
    assert not blocked_down.any() and not blocked_without_limit.any()


def test_a_basin_is_a_dead_end():
    outside, inside = (2.0, 12.0), (25.0, 6.0)
    t = _basins_map([BASIN_1])
    assert plan_path(t, outside, inside).success and not plan_path(t, inside, outside).success
    assert plan_path(_basins_map([BASIN_1], max_climb_deg=None), inside, outside).success


@pytest.mark.parametrize("basin_first", [True, False])
def test_a_tour_visits_the_dead_end_last(basin_first):
    in_basin, beyond = (25.0, 6.0), (36.0, 12.0)
    goals = [in_basin, beyond] if basin_first else [beyond, in_basin]
    tour = plan_tour(_basins_map([BASIN_1]), (2.0, 12.0), goals)
    assert tour.success, tour.message
    assert goals[tour.order[-1]] == in_basin
    assert np.isfinite(tour.cost)


def test_a_tour_with_two_dead_ends_strands_one():
    goals = [(25.0, 6.0), (25.0, 18.0), (36.0, 12.0)]
    tour = plan_tour(_basins_map([BASIN_1, BASIN_2]), (2.0, 12.0), goals)
    assert tour.success, tour.message
    assert len(tour.order) == 2 and tour.order[0] == 2 and len(tour.stranded) == 1
    assert sorted(tour.order + tour.stranded) == [0, 1, 2] and not tour.unreachable
    assert np.isfinite(tour.cost) and "stranded" in tour.message
    assert tour.to_dict()["stranded"] == tour.stranded


def test_orders_with_nodes_that_cannot_be_left():
    inf = math.inf
    cost = np.array(  # nodes 1 and 2 are dead ends
        [
            [0.0, 1.0, 2.0, 5.0],
            [inf, 0.0, inf, inf],
            [inf, inf, 0.0, inf],
            [inf, 1.0, 1.5, 0.0],
        ]
    )
    assert held_karp_order(cost) == [3, 1]
    assert nearest_neighbour_order(cost) == [1]
    assert sorted(held_karp_order(np.where(np.isinf(cost), 9.0, cost))) == [1, 2, 3]
