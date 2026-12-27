"""The A* against a reference Dijkstra, and the routes planned with it."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from _planning import grid_of, reference_costs
from drone_lab.paths import polyline_length
from drone_lab.teaming.planner import (
    astar,
    cost_to_come,
    direction_costs,
    no_climb_masks,
    plan_path,
    reachable_cells,
    reachable_mask,
)
from drone_lab.teaming.polyline import evenly_spaced, path_cost, shortcut_path
from drone_lab.teaming.traversability import Footprint, TraversabilityCfg, compute_traversability

SQRT2 = math.sqrt(2.0)
AXES = {(0, 1): 0, (1, 0): 1, (1, 1): 2, (1, -1): 3}  # move (dy, dx), either way -> layer of the direction costs


def _path_cost(cost, path, resolution, direction_cost=None):
    total = 0.0
    for (y1, x1), (y2, x2) in zip(path[:-1], path[1:], strict=True):
        dy, dx = int(y2 - y1), int(x2 - x1)
        assert max(abs(dy), abs(dx)) == 1, "a path moves between neighbours"
        half_length = 0.5 * resolution * math.hypot(dx, dy)
        total += half_length * (cost[y1, x1] + cost[y2, x2])
        if direction_cost is not None:
            extra = direction_cost[AXES.get((dy, dx), AXES.get((-dy, -dx)))]
            total += half_length * (extra[y1, x1] + extra[y2, x2])
    return total


def _random_cost(rng, n, obstacle_fraction):
    cost = 1.0 + 4.0 * rng.random((n, n))
    cost[rng.random((n, n)) < obstacle_fraction] = np.inf
    cost[0, 0] = cost[-1, -1] = 1.0
    return cost


def _random_map(rng, n=20, **cfg):
    """Random cell costs and a random gradient up to about 40 deg, so that a climb limit makes some moves one-way."""
    grid, x, _ = grid_of(0.25 * n, 0.25 * n)
    t = compute_traversability(np.zeros_like(x), grid, TraversabilityCfg(max_slope_deg=23.0, **cfg))
    t.cost = _random_cost(rng, n, 0.15)
    t.gradient = rng.normal(scale=0.3, size=(2, n, n))
    return t


def test_cost_to_come_is_the_astar_cost_of_every_cell():
    rng = np.random.default_rng(11)
    one_way = 0
    for cfg in ({}, {"w_cross_slope": 6.0}, {"max_climb_deg": 12.0}, {"w_cross_slope": 6.0, "max_climb_deg": 12.0}):
        for _ in range(3):
            t = _random_map(rng, **cfg)
            extra, masks = direction_costs(t), no_climb_masks(t)
            assert (extra is None) == ("w_cross_slope" not in cfg)
            assert (masks is None) == ("max_climb_deg" not in cfg)
            free = [(int(iy), int(ix)) for iy, ix in np.argwhere(np.isfinite(t.cost))]
            start = free[rng.integers(len(free))]
            come = cost_to_come(t, start)
            assert come[start] == 0.0
            reach = reachable_cells(t.cost, start, masks)
            assert np.array_equal(np.isfinite(come), reach)
            one_way += reach.sum() < reachable_mask(t.cost, start).sum()
            for k in rng.choice(len(free), 30, replace=False):
                _, cost, _ = astar(t.cost, start, free[k], resolution=0.25, direction_cost=extra, no_climb=masks)
                assert come[free[k]] == pytest.approx(cost, rel=1e-9), (cfg, start, free[k])
    assert one_way >= 3


def test_cost_to_come_matches_the_reference():
    rng = np.random.default_rng(5)
    for trial in range(6):
        t = _random_map(rng, n=18, w_cross_slope=6.0 * (trial % 2))
        reference = reference_costs(t.cost, [(0, 0)], 0.25, direction_costs(t))[0]
        np.testing.assert_allclose(cost_to_come(t, (0, 0)), reference, rtol=1e-9)
    t.cost[0, 0] = np.inf
    assert np.isinf(cost_to_come(t, (0, 0))).all()
    with pytest.raises(ValueError):
        cost_to_come(t, (18, 0))


@pytest.mark.parametrize("with_direction_costs", [False, True])
def test_astar_is_optimal(with_direction_costs):
    rng = np.random.default_rng(42)
    solved = 0
    for trial in range(16):
        cost = _random_cost(rng, 20, 0.12 + 0.01 * trial)
        extra = 3.0 * rng.random((4, 20, 20)) if with_direction_costs else None
        reference = reference_costs(cost, [(0, 0)], 0.25, extra)[0, 19, 19]
        path, total, expanded = astar(cost, (0, 0), (19, 19), resolution=0.25, direction_cost=extra)
        if math.isinf(reference):
            assert len(path) == 0 and math.isinf(total)
            continue
        solved += 1
        assert abs(total - reference) < 1e-9
        assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (19, 19)
        assert np.isfinite(cost[tuple(path.T)]).all()
        assert abs(_path_cost(cost, path, 0.25, extra) - total) < 1e-9
        assert expanded <= np.isfinite(cost).sum()
    assert solved >= 8


def test_astar_avoids_an_expensive_direction():
    extra = np.zeros((4, 12, 12))
    extra[1] = 5.0  # moves along y alone
    path, total, _ = astar(np.ones((12, 12)), (0, 0), (5, 11), direction_cost=extra)
    steps = np.abs(np.diff(path, axis=0))
    assert not np.any((steps[:, 0] == 1) & (steps[:, 1] == 0))
    assert abs(total - (6.0 + 5.0 * SQRT2)) < 1e-9
    with pytest.raises(ValueError):
        astar(np.ones((12, 12)), (0, 0), (0, 11), direction_cost=np.zeros((4, 3, 3)))


def test_astar_on_open_ground_walks_the_octile_distance():
    path, total, _ = astar(np.ones((30, 40)), (2, 3), (20, 35), resolution=0.5)
    assert abs(total - 0.5 * (32 + (SQRT2 - 1) * 18)) < 1e-9
    assert len(path) == 33


def test_astar_goes_through_the_gap():
    cost = np.ones((21, 21))
    cost[:, 10] = np.inf
    cost[17, 10] = 1.0
    path, _, _ = astar(cost, (2, 2), (2, 18))
    assert (17, 10) in [tuple(p) for p in path]
    assert np.isfinite(cost[tuple(path.T)]).all()


def test_astar_does_not_squeeze_between_two_corners():
    cost = np.ones((5, 5))
    cost[1, 2] = cost[2, 1] = np.inf
    path, _, _ = astar(cost, (1, 1), (2, 2))
    assert len(path) > 2 and [1, 1] not in np.diff(path, axis=0).tolist()


def test_astar_finds_no_way_to_a_walled_in_goal():
    cost = np.ones((9, 9))
    cost[3:6, 3:6] = np.inf
    cost[4, 4] = 1.0
    path, total, _ = astar(cost, (0, 0), (4, 4))
    assert len(path) == 0 and math.isinf(total)


def test_astar_prefers_a_cheap_detour():
    cost = np.ones((15, 31))
    cost[:12, 15] = 50.0
    path, total, _ = astar(cost, (2, 2), (2, 28))
    assert path[:, 0].max() >= 12
    _, straight, _ = astar(np.ones((15, 31)), (2, 2), (2, 28))
    assert straight < total < straight + 49.0


def test_path_cost_adds_the_cross_slope():
    grid, x, _ = grid_of(8.0, 8.0, 0.1)
    z = math.tan(math.radians(15.0)) * x
    cfg = TraversabilityCfg(max_slope_deg=22.0, inflation_buffer_m=0.0)
    plain = compute_traversability(z, grid, cfg)
    directional = compute_traversability(z, grid, replace(cfg, w_cross_slope=6.0))
    along = np.array([[2.0, 4.0], [6.0, 4.0]])
    across = np.array([[4.0, 2.0], [4.0, 6.0]])
    base = path_cost(plain, along)
    assert abs(path_cost(plain, across) - base) < 1e-9
    assert abs(path_cost(directional, along) - base) < 1e-9
    assert abs(path_cost(directional, across) - base - 4.0 * 6.0 * (15.0 / 22.0) ** 2) < 1e-6


def _corridor():
    """10 m x 10 m of flat ground, a 0.6 m high wall at x = 4 .. 4.8 m with a gap at y = 5.5 .. 7 m."""
    grid, x, _ = grid_of(10.0, 10.0, 0.1)
    z = np.zeros_like(x)
    z[0:55, 40:48] = 0.6
    z[70:100, 40:48] = 0.6
    return grid, z


def test_plan_path_avoids_the_wall_and_stops_next_to_the_person():
    grid, z = _corridor()
    person = Footprint(8.0, 2.0, 0.6, "person")
    t = compute_traversability(z, grid, TraversabilityCfg(robot_radius_m=0.35), footprints=[person])
    plan = plan_path(t, (1.0, 2.0), (person.x, person.y))
    assert plan.success, plan.message
    path = plan.path_xy
    at_wall = path[(path[:, 0] > 4.0) & (path[:, 0] < 4.8)]
    assert len(at_wall) > 0 and np.all((at_wall[:, 1] > 5.5) & (at_wall[:, 1] < 7.0))
    assert np.isfinite(t.sample(t.cost, path)).all()
    assert t.sample(t.clearance, path).min() >= 0.35 - 1e-9

    to_person = np.linalg.norm(path[-1] - [person.x, person.y])
    assert 0.6 + 0.35 - 0.1 <= to_person <= 0.6 + 0.35 + 0.3
    assert abs(plan.goal_snap_m - to_person) < 0.1

    # smoothed: shorter than the path through the cells and evenly spaced, with the same ends
    assert plan.length_m < plan.raw_length_m
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() <= 0.1 + 1e-6
    assert np.allclose(path[0], plan.raw_xy[0]) and np.allclose(path[-1], plan.raw_xy[-1])
    assert plan.path_cost <= 1.05 * plan.graph_cost


def test_plan_path_moves_the_ends_and_says_why_it_fails():
    grid, z = _corridor()
    z[55:70, 40:48] = 0.6  # no gap: the east side is cut off
    t = compute_traversability(z, grid, TraversabilityCfg())

    from_the_wall = plan_path(t, (4.2, 2.0), (2.0, 8.0), max_start_snap_m=2.0)
    assert from_the_wall.success and from_the_wall.start_snap_m > 0.3 and from_the_wall.start_snapped_xy[0] < 4.0

    cut_off = plan_path(t, (1.0, 2.0), (8.0, 5.0), max_goal_snap_m=2.0)
    assert not cut_off.success and "not reachable" in cut_off.message
    assert cut_off.failure == "unreachable" and not cut_off.start_failed

    as_near_as_it_gets = plan_path(t, (1.0, 2.0), (8.0, 5.0), max_goal_snap_m=10.0)
    assert as_near_as_it_gets.success and as_near_as_it_gets.to_dict()["failure"] == as_near_as_it_gets.failure == ""
    assert as_near_as_it_gets.path_xy[-1][0] < 4.0 and as_near_as_it_gets.goal_snap_m > 4.0

    start_off_the_map = plan_path(t, (-5.0, 2.0), (2.0, 2.0))
    assert not start_off_the_map.success and "outside" in start_off_the_map.message
    assert start_off_the_map.failure == "start_outside" and start_off_the_map.start_failed

    start_in_the_wall = plan_path(t, (4.4, 6.2), (2.0, 2.0), max_start_snap_m=0.2)
    assert start_in_the_wall.failure == "start_blocked" and start_in_the_wall.start_failed
    assert "no free cell" in start_in_the_wall.message

    goal_off_the_map = plan_path(t, (1.0, 2.0), (12.0, 2.0))
    assert goal_off_the_map.failure == "goal_outside" and not goal_off_the_map.start_failed


def test_shortcuts_do_not_raise_the_cost():
    rng = np.random.default_rng(3)
    grid, x, y = grid_of(15.0, 15.0)
    z = 0.6 * np.sin(x / 2.0) * np.cos(y / 2.5)
    for _ in range(6):
        cx, cy = rng.integers(8, 52, 2)
        z[cy - 2 : cy + 2, cx - 2 : cx + 2] += 1.0
    t = compute_traversability(z, grid, TraversabilityCfg())
    plan = plan_path(t, (1.5, 1.5), (13.5, 13.5), smooth=False)
    assert plan.success, plan.message
    raw = plan.raw_xy
    short = shortcut_path(t, raw, tolerance=0.02)
    assert len(short) <= len(raw) and np.allclose(short[0], raw[0]) and np.allclose(short[-1], raw[-1])
    assert math.isfinite(path_cost(t, short)) and path_cost(t, short) <= 1.02 * path_cost(t, raw) + 1e-9


def test_evenly_spaced():
    line = evenly_spaced(np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [3.0, 4.0]]), 0.25)
    assert np.allclose(line[0], [0, 0]) and np.allclose(line[-1], [3, 4])
    assert abs(polyline_length(line) - 7.0) < 1e-6
    spacing = np.linalg.norm(np.diff(line, axis=0), axis=1)
    assert np.all(spacing <= 0.25 + 1e-9) and np.all(spacing > 0.2)
