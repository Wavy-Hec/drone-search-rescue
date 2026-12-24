"""Obstacles that only the surface map shows: the mask, the route around them, and the script on such reports."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from drone_lab.mapping import GridSpec
from drone_lab.paths import Area
from drone_lab.teaming.inputs import carry_to_grid, extend_with_apron, load_surface, surface_obstacles
from drone_lab.teaming.planner import plan_path
from drone_lab.teaming.robots import ROBOTS
from drone_lab.teaming.traversability import TraversabilityCfg, compute_traversability

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = str(PROJECT / "scripts" / "rescue_finale.py")


def _distance_to_box(xy: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    """Distance of the points ``(N, 2)`` to a rectangle [m], 0 inside it."""
    dx = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0.0)
    return np.hypot(dx, dy)


def test_surface_obstacles_need_both_maps_and_the_height():
    nan = np.nan
    elevation = np.array([[0.0, 0.0, 0.0, 0.0, -2.0], [1.0, 1.0, nan, nan, 1.0]])
    surface = np.array([[0.0, 0.2, 0.25, -1.0, -1.5], [1.5, nan, 3.0, nan, 1.75]])
    # heights above the terrain: 0, 0.2, 0.25, -1, 0.5 | 0.5, not seen, unknown terrain, neither, 0.75
    mask = surface_obstacles(elevation, surface)
    assert mask.dtype == bool
    assert mask.tolist() == [[False, False, True, False, True], [True, False, False, False, True]]
    # exactly at the threshold is not an obstacle; a higher threshold keeps only what is taller
    assert surface_obstacles(elevation, surface, 0.5).tolist() == [[False] * 5, [False, False, False, False, True]]
    assert surface_obstacles(elevation, surface, min_height_m=1.0).sum() == 0
    with pytest.raises(ValueError):
        surface_obstacles(elevation, surface[:, :4])


def _flat_site_with_a_box():
    """12 m x 8 m of flat ground in 0.1 m cells and the cells of a 1 m x 1 m box around (6, 4)."""
    g = GridSpec(0.0, 0.0, 0.1, 120, 80)
    xs, ys = g.cell_centers()
    box = (np.abs(xs[None, :] - 6.0) < 0.5) & (np.abs(ys[:, None] - 4.0) < 0.5)
    return g, np.zeros(g.shape), box


def test_obstacle_cells_are_no_go_and_inflated_by_the_robot_radius():
    g, z, box = _flat_site_with_a_box()
    assert box.sum() == 100
    cfg = TraversabilityCfg(robot_radius_m=0.45)
    plain = compute_traversability(z, g, cfg)
    t = compute_traversability(z, g, cfg, obstacles=box)
    assert np.array_equal(t.lethal_obstacles, box) and not t.lethal_objects.any()
    assert t.summary()["surface_obstacle_fraction"] == round(100 / 9600, 4)
    # brute force: no-go = what was no-go already, or a cell centre closer than the robot radius to a box cell centre
    xs, ys = g.cell_centers()
    by, bx = np.nonzero(box)
    d = np.hypot(xs[None, :, None] - xs[bx], ys[:, None, None] - ys[by]).min(axis=2)
    assert np.array_equal(t.lethal, plain.lethal | (d < 0.45))
    assert np.isinf(t.cost[t.lethal]).all() and np.isfinite(t.cost[~t.lethal]).all()
    assert abs(t.sample(t.clearance, np.array([[8.05, 4.05]]))[0] - 1.6) < 1e-9  # 16 cells east of the box
    # beyond the soft band around the box the cost is what it was
    far = d > 0.45 + cfg.inflation_buffer_m + 0.1
    assert np.array_equal(t.cost[far], plain.cost[far])

    # without obstacles nothing changes: the layer is empty and the result is the one of an empty mask
    assert plain.lethal_obstacles.shape == g.shape and not plain.lethal_obstacles.any()
    assert plain.summary()["surface_obstacle_fraction"] == 0.0
    empty = compute_traversability(z, g, cfg, obstacles=np.zeros(g.shape, dtype=bool))
    assert np.array_equal(empty.cost, plain.cost) and np.array_equal(empty.lethal, plain.lethal)

    # the mask is checked: the grid's shape, booleans (not, say, the heights themselves)
    for wrong in (box[:, :-1], box[:1], box.astype(float)):  # a mask of one row would broadcast
        with pytest.raises(ValueError):
            compute_traversability(z, g, cfg, obstacles=wrong)


def test_route_goes_around_a_box_the_detector_did_not_pin():
    g, z, box = _flat_site_with_a_box()
    cfg = TraversabilityCfg(robot_radius_m=0.45)
    start, goal = (2.0, 4.0), (10.0, 4.0)  # the box lies on the straight line between them
    edges = (5.5, 6.5, 3.5, 4.5)

    # the planner knows objects from the pins only: no pin, so the route runs straight through the box
    through = plan_path(compute_traversability(z, g, cfg), start, goal)
    assert through.success and abs(through.length_m - 8.0) < 1e-6
    assert np.abs(through.path_xy[:, 1] - 4.05).max() < 1e-9  # along the cell row of the start and the goal
    assert (_distance_to_box(through.path_xy, *edges) == 0.0).sum() >= 10

    t = compute_traversability(z, g, cfg, obstacles=box)
    around = plan_path(t, start, goal)
    assert around.success and around.length_m > through.length_m + 0.2
    assert np.allclose(around.path_xy[0], (2.05, 4.05)) and np.allclose(around.path_xy[-1], (10.05, 4.05))
    assert np.abs(around.path_xy[:, 1] - 4.0).max() > 0.5 + 0.45  # passes beside the box and its clearance
    # every cell the route passes through is at least the robot radius from every cell of the box (centre to
    # centre: the distance the inflation uses)
    xs, ys = g.cell_centers()
    by, bx = np.nonzero(box)
    iy, ix, inside = t.world_to_cell(around.path_xy[:, 0], around.path_xy[:, 1])
    assert inside.all()
    d_cells = np.hypot(xs[ix][:, None] - xs[bx], ys[iy][:, None] - ys[by]).min(axis=1)
    assert d_cells.min() >= 0.45
    # the route itself: a route point is up to half a cell diagonal from its cell's centre, and the box edge up to
    # half a cell diagonal from the centre of a box cell
    assert _distance_to_box(around.path_xy, *edges).min() >= 0.45 - math.sqrt(2.0) * g.resolution


def test_values_keep_their_place_on_a_grown_grid():
    # by hand: two more columns in the west, one more row in the south, one column east, two rows north
    g = GridSpec(1.0, 2.0, 0.5, 4, 3)
    mask = np.zeros(g.shape, dtype=bool)
    mask[0, 0] = mask[1, 2] = mask[2, 3] = True
    out = carry_to_grid(mask, g, GridSpec(0.0, 1.5, 0.5, 7, 6), False)
    expected = np.zeros((6, 7), dtype=bool)
    expected[1, 2] = expected[2, 4] = expected[3, 5] = True
    assert out.dtype == bool and np.array_equal(out, expected)
    assert np.array_equal(carry_to_grid(mask, g, g, False), mask)  # the same grid: unchanged

    # a height map: its values at their cells, NaN (nothing known) on the cells the grid gained
    heights = np.arange(12, dtype=np.float32).reshape(3, 4)
    heights[1, 1] = np.nan
    out = carry_to_grid(heights, g, GridSpec(0.0, 1.5, 0.5, 7, 6), np.nan)
    assert out.dtype == np.float32 and out.shape == (6, 7)
    assert np.array_equal(out[1:4, 2:6], heights, equal_nan=True)
    assert np.isnan(out).sum() == 42 - 12 + 1  # every new cell, and the one that was unknown already

    # a survey map grown by the site's apron: every marked cell stays at its world position, nothing is added
    grid = GridSpec(-20.125, -20.125, 0.25, 161, 161)
    mask = np.random.default_rng(3).random(grid.shape) < 0.02
    mask[0, 0] = mask[-1, -1] = True  # the map's corners
    _, new, _ = extend_with_apron(np.zeros(grid.shape), grid, (-20.0, 20.0, -20.0, 20.0), (-26.0, 26.0, -26.0, 26.0))
    assert new.shape == (209, 209)
    out = carry_to_grid(mask, grid, new, False)

    def marked(m, grd):
        xs, ys = grd.cell_centers()  # multiples of 0.125 m: exact in floating point
        iy, ix = np.nonzero(m)
        return sorted(zip(xs[ix].tolist(), ys[iy].tolist(), strict=True))

    assert out.shape == new.shape and out.sum() == mask.sum()
    assert marked(out, new) == marked(mask, grid)

    # only a grid with the same cells that contains the map will do
    with pytest.raises(ValueError):
        carry_to_grid(mask[:, :-1], grid, new, False)
    for wrong in (
        GridSpec(-26.125, -26.125, 0.5, 105, 105),  # other cells
        GridSpec(-26.0, -26.125, 0.25, 209, 209),  # half a cell off
        GridSpec(-20.125, -20.125, 0.25, 160, 161),  # too small
        GridSpec(-19.125, -26.125, 0.25, 209, 209),  # cuts off the west
    ):
        with pytest.raises(ValueError):
            carry_to_grid(mask, grid, wrong, False)


def test_load_surface_from_a_report_folder(tmp_path):
    grid = GridSpec(-2.0, -1.0, 0.5, 8, 6)
    surface_max = np.arange(48, dtype=np.float32).reshape(6, 8)
    surface_max[2, 3] = np.nan  # the camera saw nothing there
    maps = tmp_path / "maps"
    maps.mkdir()
    assert load_surface(tmp_path, grid) is None  # an older report, or a survey run
    np.save(maps / "surface_max.npy", surface_max)
    np.save(maps / "surface_mean.npy", surface_max - 0.5)
    surface = load_surface(tmp_path, grid)
    assert surface.dtype == np.float64 and surface.shape == (6, 8)
    assert np.array_equal(surface, surface_max, equal_nan=True)  # the highest points, not the mean
    assert load_surface(str(tmp_path), grid) is not None  # a path as text works too
    # a surface map of another grid is refused
    for other in (surface_max.T, surface_max[:, :-1]):
        np.save(maps / "surface_max.npy", other)
        with pytest.raises(ValueError):
            load_surface(tmp_path, grid)


# Edges (x0, x1, y0, y1) [m] of the box and the tree in the reports below, 9 x 9 cells each.
BOX = (-19.125, -16.875, -19.125, -16.875)
TREE = (-24.125, -21.875, -11.125, -8.875)


def _write_report(report: Path, grid: GridSpec, elevation: np.ndarray, surface: np.ndarray, pins: list[dict]) -> Path:
    """A ground-station report with these maps and confirmed pins."""
    (report / "maps").mkdir(parents=True)
    np.save(report / "maps" / "elevation_mean.npy", elevation.astype(np.float32))
    np.save(report / "maps" / "surface_max.npy", surface.astype(np.float32))
    (report / "maps" / "grid.json").write_text(json.dumps({"elevation_grid": grid.to_dict(), "area": [-20, 20]}))
    (report / "detections.json").write_text(json.dumps({"objects": [{**p, "confirmed": True} for p in pins]}))
    return report


def _flat_mission_report(tmp: Path) -> Path:
    """A flat site with the landing pad and one person 20 m east of it pinned. The surface map also shows a 1 m tall
    box on the straight line between them, and some odds and ends."""
    grid = GridSpec.for_survey(Area(-20.0, 20.0, -20.0, 20.0), 0.25)
    assert (grid.x_min, grid.y_min, grid.shape) == (-20.125, -20.125, (161, 161))
    z = np.zeros(grid.shape)
    z[120:125, 120:125] = np.nan
    surface = np.zeros(grid.shape)
    surface[4:13, 4:13] = 1.0  # the box
    surface[40:42, 40:42] = 0.3  # a low object off the route
    surface[8:10, 68:70] = 0.3  # the person, inside the pin's footprint
    surface[100:110, 100:110] = np.nan  # not seen by the camera
    surface[120:125, 120:125] = 2.0  # something tall on terrain the drone did not map
    pins = [
        {"id": 1, "class": "landing_pad", "x": -23.0, "y": -18.0},
        {"id": 2, "class": "person", "x": -3.0, "y": -18.0},
    ]
    return _write_report(tmp / "mission", grid, z, surface, pins)


def _station_report_with_a_tree_on_the_border(tmp: Path) -> Path:
    """The site with its 6 m border on the station's own grid. The mapping rays measured the inner area only, and the
    camera also saw the border, where a tree stands between the landing pad and a person 16 m north of it."""
    grid = GridSpec(-26.125, -26.125, 0.25, 209, 209)  # cell centres at -26, -25.75, ... 26
    xs, ys = grid.cell_centers()
    in_area = (np.abs(xs[None, :]) <= 20.0) & (np.abs(ys[:, None]) <= 20.0)
    surface = np.zeros(grid.shape)
    surface[60:69, 8:17] = 3.0  # the tree
    pins = [
        {"id": 1, "class": "landing_pad", "x": -23.0, "y": -18.0},
        {"id": 2, "class": "person", "x": -23.0, "y": -2.0},
    ]
    return _write_report(tmp / "station", grid, np.where(in_area, 0.0, np.nan), surface, pins)


def _plan(out: Path, *args: str) -> tuple[dict, str]:
    """``plan.json`` and the log of ``rescue_finale.py --plan_only``."""
    r = subprocess.run(
        [sys.executable, SCRIPT, "--plan_only", "--out", str(out), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        cwd=str(PROJECT),
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads((out / "plan.json").read_text()), r.stdout


def test_rescue_finale_plans_around_what_the_surface_map_shows(tmp_path):
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    radius = ROBOTS["custom"].traversability.robot_radius_m
    report = _flat_mission_report(tmp_path)

    plan, log = _plan(tmp_path / "surface", "--report", str(report))
    assert plan["plan"]["success"] and plan["start_xy"] == [-23.0, -18.0] and plan["goal_pin"]["id"] == "2"
    # the box, the low object and the person, counted on the map grown by the apron
    assert plan["apron_cells"] > 0 and plan["grid"]["nx"] == 209
    assert plan["surface_obstacle_cells"] == 81 + 4 + 4
    assert plan["traversability"]["surface_obstacle_fraction"] == round(89 / 209**2, 4)
    # the pin had closed the person's cells already
    assert plan["surface_obstacle_cells_added"] == 81 + 4
    assert "surface map: 89 cells" in log and "; 85 of them were open ground" in log
    # every cell of the route is at least the robot radius from every cell of the box, centre to centre
    path = np.array(plan["path_xy"])
    box_centres = -19.0 + 0.25 * np.arange(9)  # the same in x and in y
    g = plan["grid"]
    cx = g["x_min"] + (np.floor((path[:, 0] - g["x_min"]) / 0.25) + 0.5) * 0.25
    cy = g["y_min"] + (np.floor((path[:, 1] - g["y_min"]) / 0.25) + 0.5) * 0.25
    d_cells = np.hypot(np.abs(cx[:, None] - box_centres).min(axis=1), np.abs(cy[:, None] - box_centres).min(axis=1))
    assert d_cells.min() >= radius
    assert _distance_to_box(path, *BOX).min() >= radius - math.sqrt(2.0) * 0.25
    assert np.abs(path[:, 1] + 18.0).max() > 1.125 + radius  # beside the box and its clearance

    pins_only, log = _plan(tmp_path / "pins_only", "--report", str(report), "--no_surface_obstacles")
    assert "--no_surface_obstacles: obstacles come from the pins only" in log
    assert pins_only["plan"]["success"] and pins_only["surface_obstacle_cells"] == 0
    assert pins_only["surface_obstacle_cells_added"] == 0
    assert pins_only["traversability"]["surface_obstacle_fraction"] == 0.0
    through = np.array(pins_only["path_xy"])
    assert (_distance_to_box(through, *BOX) == 0.0).sum() >= 10  # straight through the box
    assert pins_only["plan"]["length_m"] < plan["plan"]["length_m"] - 0.2

    # a higher threshold leaves the 0.3 m object out
    tall, log = _plan(tmp_path / "tall", "--report", str(report), "--obstacle_height", "0.5")
    assert tall["surface_obstacle_cells"] == 81 and tall["surface_obstacle_cells_added"] == 81
    assert "more than 0.5 m above" in log

    # an older report has no surface map: one line in the log, and the plan of the pins alone
    (report / "maps" / "surface_max.npy").unlink()
    old, log = _plan(tmp_path / "old", "--report", str(report))
    assert log.count("the report has no surface map") == 1 and "surface map: " not in log
    assert old["surface_obstacle_cells"] == 0 and old["path_xy"] == pins_only["path_xy"]


def test_rescue_finale_sees_what_stands_on_the_border(tmp_path):
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    radius = ROBOTS["custom"].traversability.robot_radius_m
    report = _station_report_with_a_tree_on_the_border(tmp_path)

    plan, _ = _plan(tmp_path / "surface", "--report", str(report))
    assert plan["plan"]["success"] and plan["start_xy"] == [-23.0, -18.0] and plan["goal_pin"]["id"] == "2"
    assert plan["apron_cells"] > 0 and plan["grid"]["nx"] == 209  # the border got its height; no cell was added
    assert plan["surface_obstacle_cells"] == 81 and plan["surface_obstacle_cells_added"] == 81
    path = np.array(plan["path_xy"])
    assert _distance_to_box(path, *TREE).min() >= radius - math.sqrt(2.0) * 0.25
    assert np.abs(path[:, 0] + 23.0).max() > 1.125 + radius  # beside the tree and its clearance

    pins_only, _ = _plan(tmp_path / "pins_only", "--report", str(report), "--no_surface_obstacles")
    assert pins_only["surface_obstacle_cells"] == 0
    through = np.array(pins_only["path_xy"])
    assert (_distance_to_box(through, *TREE) == 0.0).sum() >= 10  # straight through the tree
