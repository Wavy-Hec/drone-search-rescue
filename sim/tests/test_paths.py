"""Survey patterns and polyline geometry."""

from __future__ import annotations

import json
import math
from itertools import pairwise

import numpy as np
import pytest

from drone_lab.paths import (
    Area,
    build_env_paths,
    cumulative_length,
    distance_to_polyline,
    figure8,
    lawnmower,
    load_waypoints,
    point_at_arclength,
    polyline_length,
    resample_polyline,
    resolve_pattern,
    spiral,
)

AREA = Area(-20.0, 20.0, -20.0, 20.0)


def _farthest_point(area: Area, path: np.ndarray) -> float:
    """Largest horizontal distance to the path among 4000 random points of the area."""
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(area.x_min, area.x_max, 4000), rng.uniform(area.y_min, area.y_max, 4000)])
    return distance_to_polyline(points, path, planar=True)[0].max()


@pytest.mark.parametrize("turn", ["round", "square"])
def test_lawnmower_bounds_spacing_and_length(turn):
    spacing, z = 4.0, 7.5
    path = lawnmower(AREA, spacing, z, turn=turn)
    assert path.shape[1] == 3 and np.allclose(path[:, 2], z)
    # the lines stay in the area; round turns reach at most half a spacing outside it
    assert AREA.contains(path, tol=0.5 * spacing + 1e-9).all()
    ys = np.unique(np.round(path[np.isclose(np.abs(path[:, 0]), 20.0), 1], 6))
    assert np.all(np.diff(ys) <= spacing + 1e-9)
    assert ys[0] - AREA.y_min <= 0.5 * spacing + 1e-9 and AREA.y_max - ys[-1] <= 0.5 * spacing + 1e-9
    n = len(ys)
    expected = n * AREA.width + (n - 1) * (math.pi * spacing / 2 if turn == "round" else spacing)
    # a round turn is a polygon with 17 sides, so a little shorter than the half circle
    assert abs(polyline_length(path) - expected) < (0.2 if turn == "round" else 1e-6)


def test_lawnmower_covers_area():
    spacing = 4.0
    assert _farthest_point(AREA, lawnmower(AREA, spacing, 5.0)) <= 0.5 * spacing + 1e-6


def test_lawnmower_uneven_extent_and_direction_y():
    area = Area(0.0, 30.0, 0.0, 13.0)
    path = lawnmower(area, 4.0, 3.0, direction="y", turn="square")
    xs = np.unique(np.round(path[:, 0], 6))
    assert len(xs) == 8  # ceil(30 / 4) lines
    assert np.allclose(np.diff(xs), 30.0 / 8)
    assert area.contains(path, tol=1e-9).all()


@pytest.mark.parametrize("area", [AREA, Area(-20.0, 20.0, -20.0, 0.0)])
def test_spiral_inside_area_and_covers_it(area):
    spacing = 4.0
    path = spiral(area, spacing, 6.0)
    assert area.contains(path, tol=1e-9).all()
    # the worst points are the corners: the outer ring runs half a spacing inside both edges
    assert _farthest_point(area, path) <= spacing / math.sqrt(2) + 1e-6


def test_figure8_closed_and_inside():
    path = figure8(AREA, 6.0, loops=2)
    assert np.allclose(path[0], path[-1])
    assert AREA.contains(path, tol=1e-9).all()
    assert polyline_length(path) > 2 * 2 * AREA.width * 0.9


def test_several_drones_split_the_lawnmower():
    paths = build_env_paths("lawnmower", 3, AREA, 4.0, 7.0)
    assert len(paths) == 3
    y_ranges = sorted((p[:, 1].min(), p[:, 1].max()) for p in paths)
    for (_, high), (next_low, _) in pairwise(y_ranges):
        assert high < next_low
    copies = build_env_paths("lawnmower", 2, AREA, 4.0, 7.0, multi_env_mode="copy")
    assert np.allclose(copies[0], copies[1])


def test_several_drones_start_apart_on_a_closed_path_only():
    loops = build_env_paths("figure8", 2, AREA, 4.0, 7.0)
    assert not np.allclose(loops[0][0], loops[1][0])
    assert np.allclose(polyline_length(loops[0]), polyline_length(loops[1]), rtol=1e-6)
    waypoints = np.array([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 10.0, 6.0]])
    same = build_env_paths("waypoints", 2, AREA, 4.0, 7.0, waypoints=waypoints)
    assert np.allclose(same[0], waypoints) and np.allclose(same[1], waypoints)


def test_resample_and_interpolate():
    pts = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 5.0, 1.0]])
    res, s = resample_polyline(pts, 0.3)
    assert np.allclose(res[0], pts[0]) and np.allclose(res[-1], pts[-1])
    assert np.linalg.norm(np.diff(res, axis=0), axis=1).max() <= 0.3 + 1e-9
    assert abs(s[-1] - 15.0) < 1e-9 and abs(polyline_length(res) - 15.0) < 1e-9
    p = point_at_arclength(res, cumulative_length(res), [0.0, 5.0, 12.5, 99.0])
    assert np.allclose(p[:, :2], [[0, 0], [5, 0], [10, 2.5], [10, 5]])


def test_distance_to_polyline():
    line = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    q = np.array([[5.0, 2.0, 0.0], [-3.0, 4.0, 0.0], [12.0, 0.0, 1.0]])
    dist, index = distance_to_polyline(q, line)
    assert np.allclose(dist, [2.0, 5.0, math.sqrt(5.0)])
    assert np.all(index == 0)
    planar, _ = distance_to_polyline(q, line, planar=True)
    assert np.allclose(planar, [2.0, 5.0, 2.0])


def test_load_waypoints_csv_and_json(tmp_path):
    csv_path = tmp_path / "wp.csv"
    csv_path.write_text("x,y,z\n# comment\n0,0,5\n10,0\n10,10,6\n")
    assert np.allclose(load_waypoints(csv_path, default_z=7.0), [[0, 0, 5], [10, 0, 7], [10, 10, 6]])
    json_path = tmp_path / "wp.json"
    json_path.write_text(json.dumps({"waypoints": [[1, 2], [3, 4]]}))
    assert np.allclose(load_waypoints(json_path, default_z=2.0), [[1, 2, 2], [3, 4, 2]])


def test_resolve_pattern_from_flags():
    assert resolve_pattern(None, False) == "lawnmower"
    assert resolve_pattern(None, False, default=None) is None  # survey_map: the task config decides
    assert resolve_pattern("spiral", False) == "spiral"
    assert resolve_pattern(None, True) == "waypoints"
    assert resolve_pattern("waypoints", True, default=None) == "waypoints"


@pytest.mark.parametrize(("pattern", "given"), [("lawnmower", True), ("figure8", True), ("waypoints", False)])
def test_pattern_that_does_not_fit_the_waypoint_file(pattern, given):
    with pytest.raises(ValueError, match="--waypoints"):
        resolve_pattern(pattern, given)
