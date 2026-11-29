"""Climb limit: ground the robot may walk down but not up (directed moves, reachability, smoothing, tours).

The synthetic maps use a 12 deg limit with 20 deg ramps: straight up a ramp rises at 20 deg and diagonally across it
at 14.4 deg, so both are refused, while going down or level across is allowed.

numpy + scipy only (runs in env_isaaclab with ``python tests/test_teaming_climb.py`` or under pytest).
"""

from __future__ import annotations

import math

import numpy as np
from _runner import main_for

RES = 0.25
STEEP = math.tan(math.radians(20.0))
GENTLE = math.tan(math.radians(10.0))
RISE = 4.0 * STEEP  # the steep ramp climbs this much over 4 m
DEPTH = 1.5  # basins below the ground [m]


def _grid(width_m: float, height_m: float):
    from drone_lab.mapping import GridSpec

    return GridSpec(0.0, 0.0, RES, int(round(width_m / RES)), int(round(height_m / RES)))


def _centres(grid):
    x = grid.x_min + (np.arange(grid.nx) + 0.5) * RES
    y = grid.y_min + (np.arange(grid.ny) + 0.5) * RES
    return np.meshgrid(x, y)


def _cfg(**kw):
    from drone_lab.teaming import TraversabilityCfg

    base = dict(
        max_slope_deg=23.0,
        max_climb_deg=12.0,
        max_step_m=0.3,
        max_roughness_m=0.1,
        footprint_radius_m=0.45,
        robot_radius_m=0.3,
        inflation_buffer_m=0.0,
    )
    base.update(kw)
    return TraversabilityCfg(**base)


def _ramp_map(**kw):
    """24 m x 8 m: flat at z = 0 up to x = 8 m, a 20 deg ramp to x = 12 m, flat on top after it."""
    from drone_lab.teaming import compute_traversability

    g = _grid(24.0, 8.0)
    xx, _ = _centres(g)
    return compute_traversability(STEEP * np.clip(xx - 8.0, 0.0, 4.0), g, _cfg(**kw))


def _two_lane_map(**kw):
    """24 m x 16 m: for y < 8 m the 20 deg ramp of :func:`_ramp_map`, for y >= 8 m a 10 deg ramp to the same top
    (x = 8 .. 8 + RISE / tan 10 deg); where the lanes differ in height a ledge separates them."""
    from drone_lab.teaming import compute_traversability

    g = _grid(24.0, 16.0)
    xx, yy = _centres(g)
    steep = STEEP * np.clip(xx - 8.0, 0.0, 4.0)
    gentle = np.minimum(GENTLE * np.clip(xx - 8.0, 0.0, None), RISE)
    return compute_traversability(np.where(yy < 8.0, steep, gentle), g, _cfg(**kw))


def _basins_map(basins, **kw):
    """40 m x 24 m of flat ground at z = 0 with basins ``(x0, y0, x1, y1)`` 1.5 m deep behind vertical walls. Each
    is reached only through a 3 m wide trench from the west, 6 m long, that runs down at 20 deg to the basin's
    floor: the robot can walk into a basin but not out of it."""
    from drone_lab.teaming import compute_traversability

    g = _grid(40.0, 24.0)
    xx, yy = _centres(g)
    z = np.zeros(g.shape)
    for x0, y0, x1, y1 in basins:
        z[(xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)] = -DEPTH
        trench = (np.abs(yy - 0.5 * (y0 + y1)) <= 1.5) & (xx >= x0 - 6.0) & (xx < x0)
        z[trench] = -np.clip(STEEP * (xx[trench] - (x0 - 6.0)), 0.0, DEPTH)
    return compute_traversability(z, g, _cfg(**kw))


BASIN_1 = (20.0, 2.0, 30.0, 10.0)
BASIN_2 = (20.0, 14.0, 30.0, 22.0)


def test_no_climb_limit_by_default():
    from drone_lab.teaming import TraversabilityCfg
    from drone_lab.teaming.planner import no_climb_masks

    assert TraversabilityCfg().max_climb_deg is None
    t = _ramp_map(max_climb_deg=None)
    assert not t.climb_limited and no_climb_masks(t) is None
    assert not t.no_climb(1.0, 0.0).any()
    # a limit at or above the slope limit changes nothing either
    assert not _ramp_map(max_climb_deg=23.0).climb_limited


def test_ramp_can_be_walked_down_but_not_up():
    from drone_lab.teaming import plan_path

    t = _ramp_map()
    ramp = (t.slope_deg > 19.0) & np.isfinite(t.cost)
    assert ramp.any()
    s = math.sqrt(0.5)
    assert t.no_climb(1.0, 0.0)[ramp].all()  # straight up: 20 deg
    assert t.no_climb(s, s)[ramp].all() and t.no_climb(s, -s)[ramp].all()  # diagonally up: 14.4 deg
    assert not t.no_climb(-1.0, 0.0)[ramp].any() and not t.no_climb(-s, s)[ramp].any()  # down
    assert not t.no_climb(0.0, 1.0)[ramp].any()  # level across
    up = plan_path(t, (2.0, 4.0), (20.0, 4.0))
    down = plan_path(t, (20.0, 4.0), (2.0, 4.0))
    assert not up.success and up.failure == "unreachable"
    assert down.success and math.isfinite(down.path_cost)
    # without the limit both ways work and give the same route length
    free = _ramp_map(max_climb_deg=None)
    a, b = plan_path(free, (2.0, 4.0), (20.0, 4.0)), plan_path(free, (20.0, 4.0), (2.0, 4.0))
    assert a.success and b.success and abs(a.length_m - b.length_m) < 0.5
    # a limit above the diagonal's 14.4 deg lets the robot up the ramp at an angle
    assert plan_path(_ramp_map(max_climb_deg=16.0), (2.0, 4.0), (20.0, 4.0)).success


def test_detour_over_the_gentle_ramp():
    from drone_lab.teaming import plan_path

    # without a slope cost the shortest way is the cheapest: straight up the steep lane
    start, goal = (2.0, 4.0), (22.0, 4.0)
    direct = plan_path(_two_lane_map(max_climb_deg=None, w_slope=0.0), start, goal)
    assert direct.success and direct.path_xy[:, 1].max() < 8.0
    t = _two_lane_map(w_slope=0.0)
    detour = plan_path(t, start, goal)
    assert detour.success and detour.path_xy[:, 1].max() > 8.0  # over the gentle lane
    assert detour.length_m > direct.length_m
    assert math.isfinite(detour.path_cost)
    # no piece of the smoothed path rises more steeply than the limit
    p = detour.path_xy
    d = np.diff(p, axis=0)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    assert not t.no_climb_at(p[:-1], u).any() and not t.no_climb_at(p[1:], u).any()


def test_path_cost_refuses_a_climb_and_allows_the_descent():
    from drone_lab.teaming.planner import path_cost

    t = _ramp_map()
    up = np.array([[6.0, 4.0], [14.0, 4.0]])
    assert math.isinf(path_cost(t, up))
    assert math.isfinite(path_cost(t, up[::-1]))
    assert math.isfinite(path_cost(_ramp_map(max_climb_deg=None), up))


def test_reachability_matches_astar():
    from drone_lab.teaming.planner import astar, no_climb_masks, reachable_cells, reachable_mask

    for t in (_ramp_map(), _two_lane_map(), _basins_map([BASIN_1])):
        masks = no_climb_masks(t)
        cells = np.argwhere(np.isfinite(t.cost))
        rng = np.random.default_rng(3)
        for _ in range(12):
            s = tuple(cells[rng.integers(len(cells))])
            reach = reachable_cells(t.cost, s, masks)
            # without the masks it is the undirected labelling, and the directed one never reaches more
            assert np.array_equal(reachable_cells(t.cost, s), reachable_mask(t.cost, s))
            assert np.all(reach <= reachable_mask(t.cost, s))
            for _ in range(4):
                goal = tuple(cells[rng.integers(len(cells))])
                path, _, _ = astar(t.cost, s, goal, resolution=RES, no_climb=masks)
                assert (len(path) > 0) == bool(reach[goal]), (s, goal)


def test_route_watch_sees_a_climb_as_blocked():
    from drone_lab.teaming.replan import route_cost_profile

    up = np.column_stack([np.linspace(4.0, 16.0, 49), np.full(49, 4.0)])
    _, blocked_up = route_cost_profile(_ramp_map(), up)
    _, blocked_down = route_cost_profile(_ramp_map(), up[::-1])
    _, blocked_free = route_cost_profile(_ramp_map(max_climb_deg=None), up)
    on_ramp = (up[:, 0] > 8.5) & (up[:, 0] < 11.5)
    assert blocked_up[on_ramp].all() and not blocked_up[~on_ramp & (up[:, 0] < 7.5)].any()
    assert not blocked_down.any() and not blocked_free.any()


def test_astar_checks_the_mask_shape():
    from drone_lab.teaming.planner import astar

    try:
        astar(np.ones((4, 5)), (0, 0), (3, 4), no_climb=np.zeros((4, 4, 5), dtype=bool))
    except ValueError as exc:
        assert "(8, 4, 5)" in str(exc)
    else:
        raise AssertionError("a mask of the wrong shape must be refused")


def test_basin_is_a_dead_end():
    from drone_lab.teaming import plan_path

    t = _basins_map([BASIN_1])
    into = plan_path(t, (2.0, 12.0), (25.0, 6.0))
    out = plan_path(t, (25.0, 6.0), (2.0, 12.0))
    assert into.success and not out.success
    free = _basins_map([BASIN_1], max_climb_deg=None)
    assert plan_path(free, (25.0, 6.0), (2.0, 12.0)).success


def test_tour_visits_the_dead_end_last():
    from drone_lab.teaming import plan_tour

    t = _basins_map([BASIN_1])
    in_basin, beyond = (25.0, 6.0), (36.0, 12.0)
    for goals in ([in_basin, beyond], [beyond, in_basin]):
        tour = plan_tour(t, (2.0, 12.0), goals)
        assert tour.success, tour.message
        assert tuple(goals[tour.order[-1]]) == in_basin  # there is no way out of the basin
        assert np.isfinite(tour.cost)


def test_tour_with_two_dead_ends_strands_one():
    from drone_lab.teaming import plan_tour

    t = _basins_map([BASIN_1, BASIN_2])
    goals = [(25.0, 6.0), (25.0, 18.0), (36.0, 12.0)]
    tour = plan_tour(t, (2.0, 12.0), goals)
    # the robot can end in one basin, not visit both: the goal beyond and one basin, the other basin stranded
    assert tour.success, tour.message
    assert len(tour.order) == 2 and tour.order[0] == 2 and len(tour.stranded) == 1
    assert sorted(tour.order + tour.stranded) == [0, 1, 2] and not tour.unreachable
    assert np.isfinite(tour.cost) and "stranded" in tour.message
    assert tour.to_dict()["stranded"] == tour.stranded


def test_orders_with_a_node_that_cannot_be_left():
    from drone_lab.teaming.tour import held_karp_order, nearest_neighbour_order

    inf = math.inf
    # nodes 1 and 2 are dead ends (nothing finite leaves them), node 3 is not
    cost = np.array(
        [
            [0.0, 1.0, 2.0, 5.0],
            [inf, 0.0, inf, inf],
            [inf, inf, 0.0, inf],
            [inf, 1.0, 1.5, 0.0],
        ]
    )
    assert held_karp_order(cost) == [3, 1]  # the largest set with a route, the cheapest of them: 5 + 1
    assert nearest_neighbour_order(cost) == [1]  # greedy: into the first dead end, and stuck there
    # with every node leavable the full order comes back
    ok = np.where(np.isinf(cost), 9.0, cost)
    assert sorted(held_karp_order(ok)) == [1, 2, 3]


def test_custom_quadruped_limits_climbing():
    from drone_lab.teaming.robots import ROBOTS

    cfg = ROBOTS["custom"].traversability
    assert cfg.max_climb_deg is not None and cfg.max_climb_deg < cfg.max_slope_deg
    assert ROBOTS["go2"].traversability.max_climb_deg is None


if __name__ == "__main__":
    main_for(globals(), "test_teaming_climb")
