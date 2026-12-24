"""Height map, ground truth and survey metrics on made-up terrain."""

from __future__ import annotations

import numpy as np
import pytest

from _heightfield import heightfield_mesh
from drone_lab.mapping import (
    ElevationMapper,
    GridSpec,
    MeshHeightQuery,
    elevation_map,
    grid_offsets,
    ground_truth_map,
    truth_at_hits_map,
)
from drone_lab.paths import Area, lawnmower, polyline_length, resample_polyline
from drone_lab.survey_summary import coverage_fraction, map_error_stats, survey_map_metrics, tracking_stats

AREA = Area(-15.0, 15.0, -15.0, 15.0)
WIDE_AREA = Area(-20.0, 20.0, -20.0, 20.0)


def _hills(x, y):
    """Smooth terrain, heights from about -1 to 2.5 m."""
    return 1.2 * np.sin(x / 4.0) * np.cos(y / 5.0) + 0.8 * np.exp(-((x - 5) ** 2 + (y + 4) ** 2) / 18.0)


def _slope(x, y):
    """A plane that rises across the survey lines only."""
    return 0.5 * y + 1.0


def _fly(query: MeshHeightQuery, area: Area, spacing: float) -> np.ndarray:
    """Ray hits (N, 3) of a drone that casts its 5 m x 5 m of rays every 0.1 m along a lawnmower path."""
    path, _ = resample_polyline(lawnmower(area, spacing, 6.0, turn="square"), 0.1)
    rays = (path[:, None, :2] + grid_offsets()[None]).reshape(-1, 2)
    return np.column_stack([rays, query(rays)])


@pytest.fixture(scope="module")
def hills():
    return heightfield_mesh(_hills, half=18.0, step=0.1)


@pytest.fixture(scope="module")
def slope_survey():
    """The slope as a mesh, its height query, and the ray hits of a survey over it."""
    mesh = heightfield_mesh(_slope, half=24.0, step=1.0)
    query = MeshHeightQuery(*mesh)
    return mesh, query, _fly(query, WIDE_AREA, spacing=4.0)


def test_grid_spec_indexing():
    g = GridSpec.from_bounds(-1.0, 1.0, 0.0, 0.5, 0.25)
    assert (g.nx, g.ny) == (8, 2) and g.shape == (2, 8)
    ix, iy, inside = g.cell_index(np.array([-1.0, 0.99, 1.0, 0.1]), np.array([0.0, 0.49, 0.2, -0.01]))
    assert ix.tolist()[:2] == [0, 7] and iy.tolist()[:2] == [0, 1]
    assert inside.tolist() == [True, True, False, False]
    xs, ys = g.cell_centers()
    assert np.isclose(xs[0], -0.875) and np.isclose(ys[-1], 0.375)
    assert g.area_mask(Area(-0.5, 0.5, 0.0, 0.25)).sum() == 4
    assert GridSpec.from_dict(g.to_dict()) == g


@pytest.mark.parametrize(("reducer", "value"), [("median", 2.0), ("mean", 2.0), ("max", 3.0), ("min", 1.0)])
def test_reducers_and_empty_cells(reducer, value):
    g = GridSpec.from_bounds(0.0, 1.0, 0.0, 1.0, 0.5)
    pts = np.array([[0.1, 0.1, 1.0], [0.2, 0.2, 3.0], [0.3, 0.1, 2.0], [0.7, 0.2, 5.0], [np.inf, 0.0, 0.0]])
    height, count = elevation_map(pts, g, reducer)
    assert np.isclose(height[0, 0], value)
    assert np.isclose(height[0, 1], 5.0) and np.isnan(height[1, 0]) and np.isnan(height[1, 1])
    assert count.tolist() == [[3, 1], [0, 0]]


def test_median_of_an_even_count_is_the_mean_of_the_middle_two():
    g = GridSpec.from_bounds(0.0, 1.0, 0.0, 1.0, 0.5)
    height, _ = elevation_map(np.array([[0.1, 0.1, 1.0], [0.2, 0.1, 2.0]]), g, "median")
    assert np.isclose(height[0, 0], 1.5)


def test_mapper_matches_batch():
    rng = np.random.default_rng(1)
    g = GridSpec.from_area(AREA, 0.5)
    pts = np.column_stack([rng.uniform(-16, 16, (5000, 2)), rng.normal(size=5000)])
    mapper = ElevationMapper(g)
    for chunk in np.array_split(pts, 7):
        mapper.add(chunk)
    h1, c1 = mapper.finalize("median")
    h2, c2 = elevation_map(pts, g, "median")
    assert np.array_equal(c1, c2) and np.allclose(h1, h2, equal_nan=True, atol=1e-5)
    assert mapper.num_points == c2.sum()


def test_mesh_query_matches_the_surface(hills):
    rng = np.random.default_rng(0)

    def plane(x, y):
        return 0.3 * x - 0.2 * y + 1.0

    query = MeshHeightQuery(*heightfield_mesh(plane, half=5.0, step=0.5))
    q = rng.uniform(-4.9, 4.9, (2000, 2))
    assert np.allclose(query(q), plane(q[:, 0], q[:, 1]), atol=1e-9)
    assert np.isnan(query(np.array([[6.0, 0.0]]))).all()  # outside the mesh
    q = rng.uniform(-17.0, 17.0, (5000, 2))
    assert np.abs(MeshHeightQuery(*hills)(q) - _hills(q[:, 0], q[:, 1])).max() < 0.01


def test_mesh_query_takes_top_surface():
    low = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    high = [[0, 0, 2], [1, 0, 2], [0, 1, 2]]
    vertical = [[0, 0, 0], [0, 0, 5], [1, 0, 0]]
    query = MeshHeightQuery(np.array(low + high + vertical, dtype=float), np.arange(9).reshape(3, 3))
    assert np.allclose(query(np.array([[0.2, 0.2]])), 2.0)


def test_survey_map_low_error_and_full_coverage(hills):
    g = GridSpec.from_area(AREA, 0.25)
    elev, count = elevation_map(_fly(MeshHeightQuery(*hills), AREA, spacing=4.0), g, "median")
    gt, gt_range = ground_truth_map(*hills, g, supersample=3)
    stats = survey_map_metrics(elev, count, gt, gt_range, g, AREA)
    assert stats["coverage_area"] > 0.999
    assert stats["error_area"]["rmse"] < 0.03 and abs(stats["error_area"]["bias"]) < 0.01
    # and the ground truth is the surface at the cell centres
    xx, yy = np.meshgrid(*g.cell_centers())
    assert np.nanmax(np.abs(gt - _hills(xx, yy))) < 0.02


def test_coverage_drops_with_wide_spacing(hills):
    g = GridSpec.from_area(AREA, 0.25)
    _, count = elevation_map(_fly(MeshHeightQuery(*hills), AREA, spacing=8.0), g, "median")
    # 4 lines over 30 m, 7.5 m apart, and each sees a band of 5.25 m (21 rays, 0.25 m apart)
    assert 0.6 < coverage_fraction(count, g.area_mask(AREA)) < 0.78


def test_survey_grid_puts_ray_rows_on_cell_centres(slope_survey):
    """In a grid that starts at the edge of the area, every ray row lies on a cell border: 0.125 m off the centre."""
    mesh, query, hits = slope_survey
    plan = lawnmower(WIDE_AREA, 4.0, 6.0, turn="square")
    assert np.allclose(np.unique(plan[:, 1]), np.arange(-18.0, 18.1, 4.0))  # multiples of 0.25 m from the edge
    centred = GridSpec.for_survey(WIDE_AREA, 0.25)
    xs, _ = centred.cell_centers()
    assert np.isclose(centred.x_min, -20.125) and np.isclose(xs[0], -20.0) and centred.shape == (161, 161)

    def error(grid: GridSpec) -> dict:
        elev, count = elevation_map(hits, grid, "median")
        gt, gt_range = ground_truth_map(*mesh, grid, supersample=3, query=query)
        stats = survey_map_metrics(elev, count, gt, gt_range, grid, WIDE_AREA)
        assert stats["coverage_area"] > 0.999
        return stats["error_area"]

    at_edge = error(GridSpec.from_area(WIDE_AREA, 0.25))
    assert at_edge["rmse"] > 0.04 and at_edge["bias"] < -0.04
    assert error(centred)["rmse"] < 0.01 and abs(error(centred)["bias"]) < 0.005
    # Cells of 0.5 m hold two ray rows. The shift must be half the ray spacing, not half a cell. (Where two swaths
    # overlap, one row is hit twice as often as the other, so the median is not exact there.)
    half_cell = error(GridSpec.from_area(WIDE_AREA, 0.5, padding=0.25))["rmse"]
    assert half_cell > 0.04 and error(GridSpec.for_survey(WIDE_AREA, 0.5))["rmse"] < 0.5 * half_cell


@pytest.mark.parametrize("offset", [0.0, 0.05])
def test_truth_at_hits_isolates_sensor_error(slope_survey, offset):
    """Against the terrain under the same rays only the error of the sensor is left: here a constant offset."""
    mesh, query, hits = slope_survey
    hits = hits + np.array([0.0, 0.0, offset])
    g = GridSpec.from_area(WIDE_AREA, 0.25)  # ray rows on the cell borders, for a large error against the cell means
    gt, gt_range = ground_truth_map(*mesh, g, supersample=3, query=query)
    elev, count = elevation_map(hits, g, "median")
    at_hits = truth_at_hits_map(hits, g, query, "median")
    assert np.array_equal(np.isfinite(at_hits), count > 0)
    stats = survey_map_metrics(elev, count, gt, gt_range, g, WIDE_AREA, truth_at_hits=at_hits)
    sensor = stats["error_area_at_hits"]
    assert abs(sensor["bias"] - offset) < 1e-6 and abs(sensor["rmse"] - offset) < 1e-6
    if offset == 0.0:
        assert stats["error_area"]["rmse"] > 0.04


def test_truth_at_hits_without_hits(slope_survey):
    _, query, _ = slope_survey
    assert np.isnan(truth_at_hits_map(np.zeros((0, 3)), GridSpec.from_area(WIDE_AREA, 0.25), query)).all()


def test_map_error_stats():
    est = np.array([[1.0, 2.0], [np.nan, 4.5]])
    gt = np.array([[1.5, 2.0], [3.0, 4.0]])
    s = map_error_stats(est, gt)
    assert s["n_cells"] == 3 and np.isclose(s["max_abs"], 0.5) and np.isclose(s["bias"], 0.0)
    assert np.isclose(s["rmse"], np.sqrt((0.25 + 0 + 0.25) / 3))
    assert map_error_stats(np.full((2, 2), np.nan), gt)["rmse"] is None


def test_tracking_stats():
    plan = np.array([[0.0, 0.0, 5.0], [20.0, 0.0, 5.0]])
    flown = np.column_stack([np.linspace(0, 20, 50), np.full(50, 0.3), np.full(50, 5.4)])
    stats = tracking_stats(flown, plan)
    assert np.isclose(stats["cross_track_mean"], 0.3) and np.isclose(stats["distance3d_max"], 0.5)
    assert np.isclose(polyline_length(flown), 20.0)
