"""The cost map on made-up ground, and its update around a few changed cells against a full computation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _planning import grid_of
from drone_lab.mapping import GridSpec
from drone_lab.teaming.terrain_features import fill_small_holes, minmod
from drone_lab.teaming.traversability import (
    Footprint,
    IncrementalTraversability,
    TraversabilityCfg,
    compute_traversability,
    points_in_polygon,
    rasterize_footprints,
)


def _interior(a, margin=6):
    return a[margin:-margin, margin:-margin]


def test_minmod():
    a = np.array([1.0, -2.0, 3.0, 0.0, -1.0])
    b = np.array([2.0, -1.0, -3.0, 5.0, -4.0])
    assert np.allclose(minmod(a, b), [1.0, -1.0, 0.0, 0.0, -1.0])


def test_flat_ground_is_free_and_costs_one():
    grid, x, _ = grid_of(6.0, 6.0, 0.1)
    t = compute_traversability(np.zeros_like(x), grid, TraversabilityCfg(inflation_buffer_m=0.0))
    assert np.allclose(_interior(t.slope_deg), 0.0) and np.allclose(_interior(t.step), 0.0)
    assert np.allclose(_interior(t.roughness), 0.0, atol=1e-9)
    assert not _interior(t.lethal, 5).any()
    assert np.allclose(_interior(t.cost), 1.0)
    # at the edge of the grid half the plane-fit disk is missing
    assert t.unknown[0].all() and not _interior(t.unknown, 2).any()
    assert t.free_fraction() > 0.7


@pytest.mark.parametrize("resolution", [0.1, 0.25])
@pytest.mark.parametrize("deg", [5.0, 12.0])
def test_a_plane_has_its_slope_and_neither_steps_nor_roughness(resolution, deg):
    grid, x, y = grid_of(8.0, 8.0, resolution)
    k = math.tan(math.radians(deg))
    t = compute_traversability(k * x + 0.5 * k * y + 0.3, grid)
    expected = math.degrees(math.atan(k * math.hypot(1.0, 0.5)))
    assert np.allclose(_interior(t.slope_deg, 4), expected, atol=1e-6)
    assert _interior(t.step, 4).max() < 1e-9 and _interior(t.roughness, 4).max() < 1e-6
    assert not _interior(t.lethal, 4).any()


def test_cross_slope_cost_is_zero_along_the_fall_line():
    grid, x, _ = grid_of(8.0, 8.0, 0.1)
    k = math.tan(math.radians(15.0))
    t = compute_traversability(k * x, grid, TraversabilityCfg(max_slope_deg=22.0, w_cross_slope=6.0))
    assert np.allclose(_interior(t.gradient[0]), k, atol=1e-6)
    assert np.allclose(_interior(t.gradient[1]), 0.0, atol=1e-6)
    s = math.sqrt(0.5)
    across = 6.0 * (15.0 / 22.0) ** 2
    assert np.allclose(_interior(t.cross_slope_cost(-1.0, 0.0)), 0.0, atol=1e-9)
    assert np.allclose(_interior(t.cross_slope_cost(0.0, 1.0)), across)
    assert np.allclose(_interior(t.cross_slope_cost(s, s)), 6.0 * (math.degrees(math.atan(k * s)) / 22.0) ** 2)
    points = np.array([[3.0, 4.0], [5.0, 2.0]])
    directions = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(t.cross_slope_cost_at(points, directions), [across, 0.0])

    plain = compute_traversability(k * x, grid, TraversabilityCfg(max_slope_deg=22.0))
    assert np.array_equal(plain.cost, t.cost)
    assert not plain.cross_slope_cost(0.0, 1.0).any() and not plain.cross_slope_cost_at(points, directions).any()


def test_steep_ground_is_no_go_and_gentle_ground_costs_more_than_flat():
    grid, x, _ = grid_of(8.0, 8.0, 0.1)
    gentle_slope, steep_slope = math.tan(math.radians(8.0)), math.tan(math.radians(30.0))
    z = gentle_slope * np.minimum(x, 4.0) + steep_slope * np.maximum(x - 4.0, 0.0)
    cfg = TraversabilityCfg(max_slope_deg=22.0, inflation_buffer_m=0.0)
    t = compute_traversability(z, grid, cfg)
    row = grid.ny // 2
    gentle = (x[row] > 1.0) & (x[row] < 3.0)
    steep = (x[row] > 5.0) & (x[row] < 7.0)
    assert not t.lethal[row, gentle].any() and t.lethal[row, steep].all()
    assert np.all(t.cost[row, gentle] > 1.0) and np.isfinite(t.cost[row, gentle]).all()
    flat = compute_traversability(np.zeros_like(x), grid, cfg)
    assert np.all(t.cost[row, gentle] > flat.cost[row, gentle])


@pytest.mark.parametrize("resolution", [0.1, 0.25])
@pytest.mark.parametrize(("height", "lethal"), [(0.30, True), (0.06, False)])
def test_a_ledge_is_measured_in_full_and_the_limit_applies(resolution, height, lethal):
    grid, x, _ = grid_of(6.0, 6.0, resolution)
    cfg = TraversabilityCfg(max_step_m=0.12, inflation_buffer_m=0.0)
    t = compute_traversability(np.where(x < 3.0, 0.0, height), grid, cfg)
    row = grid.ny // 2
    xs = x[row]
    to_edge = np.abs(xs - 3.0)
    assert abs(np.nanmax(t.step[row]) - height) < 1e-9
    assert np.allclose(t.step[row, to_edge > 0.6], 0.0)
    assert t.lethal[row, np.argmin(to_edge)] == lethal
    if lethal:  # inflated by the robot's radius on both sides
        assert t.lethal[row, to_edge < 0.3].all()
        inside = (xs > 0.8) & (xs < xs[-1] - 0.8)
        assert not t.lethal[row, (to_edge > 0.4 + 0.35 + resolution) & inside].any()


@pytest.mark.parametrize(("sigma", "lethal"), [(0.12, True), (0.005, False)])
def test_roughness_from_bumps(sigma, lethal):
    grid, x, _ = grid_of(6.0, 6.0, 0.1)
    z = np.random.default_rng(0).normal(0.0, sigma, x.shape)
    cfg = TraversabilityCfg(max_roughness_m=0.05, max_step_m=10.0, max_slope_deg=89.0, inflation_buffer_m=0.0)
    t = compute_traversability(z, grid, cfg)
    assert 0.6 * sigma < np.median(_interior(t.roughness)) < 1.2 * sigma
    no_go = _interior(t.lethal)
    assert no_go.mean() > 0.9 if lethal else not no_go.any()


def test_unknown_cells_and_hole_filling():
    grid, x, _ = grid_of(10.0, 10.0)
    z = np.zeros_like(x)
    z[20, 20] = np.nan
    z[5:15, 5:15] = np.nan
    filled, mask = fill_small_holes(z, 2, 5)
    assert mask[20, 20] and filled[20, 20] == 0.0 and np.isnan(filled[10, 10])
    t = compute_traversability(z, grid)
    assert not t.unknown[20, 20] and not t.lethal[20, 20]
    assert t.unknown[10, 10] and t.lethal[10, 10] and np.isinf(t.cost[10, 10])
    walkable = TraversabilityCfg(unknown_is_lethal=False, unknown_cost=6.0, inflation_buffer_m=0.0)
    t = compute_traversability(z, grid, walkable)
    assert not t.lethal[10, 10] and abs(t.cost[10, 10] - 7.0) < 1e-9


def test_a_footprint_is_inflated_and_its_surroundings_cost_more():
    grid, x, y = grid_of(10.0, 10.0, 0.1)
    person = Footprint(5.0, 5.0, 0.6, "person")
    mask = rasterize_footprints(grid, [person])
    distance = np.hypot(x - 5.0, y - 5.0)
    assert np.array_equal(mask, distance <= 0.6)
    smaller_than_a_cell = rasterize_footprints(grid, [Footprint(2.04, 2.04, 0.01)])
    assert smaller_than_a_cell.sum() == 1 and smaller_than_a_cell[20, 20]

    cfg = TraversabilityCfg(robot_radius_m=0.35, inflation_buffer_m=0.8, w_inflation=3.0)
    t = compute_traversability(np.zeros_like(x), grid, cfg, footprints=[person])
    assert t.lethal_objects.sum() == mask.sum()
    to_middle = np.maximum(np.abs(x - 5.0), np.abs(y - 5.0))  # the edge of the grid is no-go as well
    assert t.lethal[distance < 0.6 + 0.25].all()
    assert not t.lethal[(distance > 0.6 + 0.35 + 0.1) & (to_middle < 4.3)].any()
    inner_ring = (distance > 1.05) & (distance < 1.15)
    outer_ring = (distance > 1.55) & (distance < 1.65)
    assert t.cost[inner_ring].min() > t.cost[outer_ring].max() > 1.0
    assert np.allclose(t.cost[(distance > 0.6 + 0.35 + 0.8 + 0.15) & (to_middle < 3.5)], 1.0)
    assert np.isfinite(t.clearance).all()
    assert abs(t.sample(t.clearance, np.array([[5.0, 7.05]]))[0] - 1.5) < 1e-9


def test_polygon_footprints():
    grid, x, y = grid_of(10.0, 10.0, 0.1)
    # 2 m x 0.6 m, turned by 30 deg
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    corners = tuple((5 + c * u - s * v, 5 + s * u + c * v) for u, v in ((-1, -0.3), (1, -0.3), (1, 0.3), (-1, 0.3)))
    mask = rasterize_footprints(grid, [Footprint(5.0, 5.0, 1.04, "pallet", polygon=corners)])
    along = np.abs(c * (x - 5) + s * (y - 5))
    across = np.abs(-s * (x - 5) + c * (y - 5))
    assert mask[(along < 0.95) & (across < 0.25)].all()
    assert not mask[(along > 1.1) | (across > 0.4)].any()
    assert abs(mask.sum() * 0.01 - 1.2) < 0.4  # [m^2]

    thinner_than_a_cell = ((1.0, 2.01), (3.0, 2.01), (3.0, 2.03), (1.0, 2.03))
    assert rasterize_footprints(grid, [Footprint(2, 2, 1, polygon=thinner_than_a_cell)])[20, 10:30].all()
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert points_in_polygon(np.array([0.5, 1.5]), np.array([0.5, 0.5]), square).tolist() == [True, False]


def test_values_at_points():
    grid = GridSpec(-5.0, -5.0, 0.2, 50, 50)
    x, y = np.meshgrid(*grid.cell_centers())
    t = compute_traversability(0.1 * x + 0.2 * y, grid)
    points = np.array([[0.0, 0.0], [1.23, -2.5], [3.3, 3.3]])
    assert np.allclose(t.height_at(points), 0.1 * points[:, 0] + 0.2 * points[:, 1], atol=1e-9)
    off_the_grid = np.array([[100.0, 0.0]])
    assert np.isnan(t.height_at(off_the_grid)[0]) and np.isnan(t.sample(t.cost, off_the_grid)[0])
    iy, ix, inside = t.world_to_cell(0.05, -0.05)
    assert inside and np.allclose(t.cell_to_world(iy, ix), (0.1, -0.1), atol=1e-9)


def _site(rng):
    """Uneven ground with a ledge, holes, two footprints and some obstacle cells."""
    grid, x, y = grid_of(20.0, 15.0)
    z = 0.15 * x + 0.3 * np.sin(x / 2.5) * np.cos(y / 2.0) + 0.4 * (x > 0.6 * x.max()) + rng.normal(0.0, 0.01, x.shape)
    z[20:25, 30:34] = np.nan
    z[5, 5] = z[40, 70] = np.nan
    z[0, :6] = np.nan
    footprints = [Footprint(5.0, 5.0, 0.8, "crate"), Footprint(15.0, 10.0, 0.6, "person")]
    obstacles = np.zeros(grid.shape, dtype=bool)
    obstacles[40:43, 60:62] = True
    return grid, z, footprints, obstacles


def _assert_same_map(a, b):
    for name in ("elevation", "gradient", "slope_deg", "step", "roughness", "clearance", "cost"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0.0, atol=1e-12, err_msg=name)
    for name in ("unknown", "lethal_terrain", "lethal_objects", "lethal_obstacles", "lethal"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


@pytest.mark.parametrize(
    "cfg",
    [
        TraversabilityCfg(),
        TraversabilityCfg(
            max_slope_deg=23.0, max_step_m=0.15, footprint_radius_m=0.45, robot_radius_m=0.45, w_cross_slope=6.0
        ),
        TraversabilityCfg(unknown_is_lethal=False, fill_holes_iterations=0, step_radius_m=0.5),
    ],
    ids=["go2", "custom", "unknown_is_free"],
)
def test_an_update_equals_a_full_computation(cfg):
    rng = np.random.default_rng(11)
    grid, z, footprints, obstacles = _site(rng)
    inc = IncrementalTraversability(z, grid, cfg, footprints, obstacles)
    _assert_same_map(inc.map, compute_traversability(z, grid, cfg, footprints, obstacles, z_ref=inc.z_ref))
    for k in range(30):
        iy, ix = rng.integers(0, grid.ny), rng.integers(0, grid.nx)
        if k % 20 == 0:
            iy = 0
        elif k % 20 == 10:
            ix = grid.nx - 1
        h, w = rng.integers(1, 9, size=2)
        cells = np.s_[iy : iy + h, ix : ix + w]
        if k % 4 == 0:  # a little higher or lower
            z[cells] += rng.normal(0.0, 0.2)
        elif k % 4 == 1:  # unknown cells get a height, known ones lose it
            z[cells] = np.where(np.isnan(z[cells]), rng.normal(0.0, 0.3, z[cells].shape), np.nan)
        else:
            obstacles[cells] = k % 4 == 2
        inc.update(z, obstacles)
        _assert_same_map(inc.map, compute_traversability(z, grid, cfg, footprints, obstacles, z_ref=inc.z_ref))


def test_update_reports_what_changed():
    grid, z, footprints, obstacles = _site(np.random.default_rng(3))
    cfg = TraversabilityCfg(footprint_radius_m=0.45, robot_radius_m=0.45)
    inc = IncrementalTraversability(z, grid, cfg, footprints, obstacles)
    _assert_same_map(inc.map, compute_traversability(z, grid, cfg, footprints, obstacles))
    assert inc.reach == 2 + 2  # two rounds of hole filling, then a plane-fit disk of two cells
    assert inc.update(z.copy(), obstacles.copy()) is None and inc.update() is None and inc.updates == 0
    assert inc.update(z + 0.02, tolerance_m=0.03) is None
    assert np.array_equal(inc.elevation, z, equal_nan=True)

    before = inc.map.cost.copy()
    with_block = z.copy()
    with_block[30:33, 10:14] += 0.5
    iy0, iy1, ix0, ix1 = inc.update(with_block, tolerance_m=0.03)
    assert inc.updates == 1
    changed = before != inc.map.cost
    assert changed.any() and changed[iy0:iy1, ix0:ix1].sum() == changed.sum()
    assert np.isinf(inc.map.cost[29, 12])  # next to the block

    with pytest.raises(ValueError):
        inc.update(z[:, :-1])
    with pytest.raises(ValueError):
        inc.update(None, obstacles.astype(float))
