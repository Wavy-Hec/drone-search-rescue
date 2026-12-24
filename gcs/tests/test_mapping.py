"""Grid, elevation map, photo map, box location, tracker and the scores against the ground truth."""

import math
import unittest

import numpy as np

from drone_gcs.geometry import C_BODY_TO_NADIR_CAM, PinholeCamera, intrinsics_from_fov, quat_from_euler, quat_to_matrix
from drone_gcs.mapping import ElevationMap, GridSpec, Orthomosaic, intersect_rays_with_map
from drone_gcs.metrics import evaluate_detections, path_length, terrain_error
from drone_gcs.state import GCSConfig, GCSState
from drone_gcs.tracking import Geolocator, ObjectTracker


def nadir_cam(x, y, z, yaw=0.0, roll=0.0, pitch=0.0):
    R = quat_to_matrix(quat_from_euler(roll, pitch, yaw)) @ C_BODY_TO_NADIR_CAM
    return PinholeCamera(intrinsics_from_fov(320, 240, 80.0), 320, 240, R, [x, y, z])


def view_of_ground(cam):
    """Pixels of flat ground at z = 0: their world points (N, 3) and the depth image."""
    u, v = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    rays = cam.rays(u.ravel(), v.ravel())
    t = (0.0 - cam.t[2]) / rays[:, 2]
    return cam.t + t[:, None] * rays, t.reshape(cam.height, cam.width).astype(np.float32)


def checkerboard(x, y):
    """True on the red squares, 1 m wide."""
    return (np.floor(x) + np.floor(y)) % 2 == 0


def render_checkerboard(cam):
    """Image and depth of a red and blue checkerboard on the ground."""
    points, depth = view_of_ground(cam)
    red = checkerboard(points[:, 0], points[:, 1])
    rgb = np.where(red[:, None], [200, 20, 20], [20, 20, 200]).astype(np.uint8)
    return rgb.reshape(cam.height, cam.width, 3), depth


def filled_map(grid, height):
    """Elevation map with one hit of ``height(X, Y)`` in the middle of every cell."""
    X, Y = np.meshgrid(*grid.cell_centers())
    elevation = ElevationMap(grid)
    elevation.add_points(np.column_stack([X.ravel(), Y.ravel(), height(X, Y).ravel()]))
    return elevation


class TestGrid(unittest.TestCase):
    def test_indices_and_area_mask(self):
        g = GridSpec.from_bounds(-1, 1, 0, 2, 0.5)
        self.assertEqual(g.shape, (4, 4))
        ix, iy, ok = g.cell_index(np.array([-1.0, 0.99, 1.0]), np.array([0.0, 1.99, 0.5]))
        np.testing.assert_array_equal(ix, [0, 3, 4])
        np.testing.assert_array_equal(ok, [True, True, False])
        self.assertEqual(int(g.area_mask((-0.5, 0.5, 0.0, 1.0)).sum()), 4)
        self.assertEqual(g.subdivided(2).shape, (8, 8))
        self.assertEqual(GridSpec.from_dict(g.to_dict()), g)

    def test_cell_centres_on_the_area_lattice_for_any_area_size(self):
        for side in (33.0, 34.0, 36.0, 37.0, 40.0, 50.0):
            for res, padding in ((0.25, None), (0.25, 5.1), (0.5, None)):
                st = GCSState()
                st.setup_grid((-side / 2, side / 2, -side / 2 + 3, side / 2 + 3), res, padding)
                xs, ys = st.grid.cell_centers()
                for c, edge in ((xs, -side / 2), (ys, -side / 2 + 3)):
                    k = (c - edge) / res
                    np.testing.assert_allclose(k, np.round(k), atol=1e-6, err_msg=f"{side} m, {res} m, pad {padding}")
                self.assertGreaterEqual(-side / 2 - st.grid.x_min, (padding or 4.0) - 1e-9)

    def test_huge_mission_gets_a_coarser_grid(self):
        st = GCSState(GCSConfig(max_grid_cells=1_000_000))
        st.setup_grid((0, 1000, 0, 1000), 0.25)  # about 5000^2 cells at 0.25 m
        self.assertLessEqual(st.grid.size, 1_000_000)
        k = st.grid.resolution / 0.25
        self.assertAlmostEqual(k, round(k))
        self.assertTrue(any("too large" in text for _, text in st.events))
        st = GCSState()
        st.setup_grid((-20, 20, -20, 20), 0.25)
        self.assertEqual(st.grid.resolution, 0.25)


class TestElevation(unittest.TestCase):
    def test_running_stats_match_bruteforce(self):
        g = GridSpec.from_bounds(0, 4, 0, 4, 1.0)
        em = ElevationMap(g)
        rng = np.random.default_rng(0)
        batches = []
        for _ in range(5):
            points = np.column_stack([rng.uniform(0, 4, 200), rng.uniform(0, 4, 200), rng.normal(1, 0.3, 200)])
            batches.append(points.astype(np.float32))
            em.add_points(batches[-1])
        P = np.concatenate(batches).astype(np.float64)
        ix, iy, _ = g.cell_index(P[:, 0], P[:, 1])
        for cy in range(4):
            for cx in range(4):
                z = P[(ix == cx) & (iy == cy), 2]
                self.assertEqual(em.count[cy, cx], len(z))
                self.assertAlmostEqual(float(em.mean()[cy, cx]), float(z.mean()), places=5)
                self.assertAlmostEqual(float(em.max()[cy, cx]), float(z.max()), places=5)
                self.assertAlmostEqual(float(em.min()[cy, cx]), float(z.min()), places=5)

    def test_invalid_points_ignored_and_coverage(self):
        em = ElevationMap(GridSpec.from_bounds(0, 2, 0, 2, 1.0))
        points = np.array(
            [[0.5, 0.5, 1], [np.inf, np.inf, np.inf], [np.nan, 0.5, 1], [5, 5, 1], [1.5, 0.5, 2]], np.float32
        )
        n = em.add_points(points, valid=[True, True, True, True, False])
        self.assertEqual(n, 1)
        self.assertAlmostEqual(em.coverage(), 0.25)
        self.assertTrue(math.isnan(em.mean()[0, 1]))
        self.assertAlmostEqual(em.height_at(0.5, 0.5), 1.0)
        self.assertAlmostEqual(em.coverage(np.array([[True, False], [False, False]])), 1.0)

    def test_ray_map_intersection_on_slope(self):
        em = filled_map(GridSpec.from_bounds(-20, 20, -20, 20, 0.05), lambda X, Y: 0.1 * X + 0.05 * Y)
        cam = nadir_cam(0, 0, 10.0, pitch=0.2)
        P, ok = intersect_rays_with_map(cam.t, cam.rays([50, 160, 300], [30, 120, 200]), em, 0.0)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(P[:, 2], 0.1 * P[:, 0] + 0.05 * P[:, 1], atol=0.03)


class TestMosaicAndGeolocation(unittest.TestCase):
    def setUp(self):
        self.grid = GridSpec.from_bounds(-10, 10, -10, 10, 0.1)

    def test_mosaic_from_depth_and_from_map(self):
        cam = nadir_cam(0.3, -0.2, 8.0, yaw=0.4, roll=0.05, pitch=-0.04)
        rgb, depth = render_checkerboard(cam)
        X, Y = np.meshgrid(*self.grid.cell_centers())
        away_from_borders = (np.abs(X - np.round(X)) > 0.15) & (np.abs(Y - np.round(Y)) > 0.15)
        for frame_depth in (depth, None):
            mosaic = Orthomosaic(self.grid, "nadir")
            n, P = mosaic.add_camera_frame(cam, rgb, frame_depth, ElevationMap(self.grid), ground_z=0.0)
            self.assertGreater(n, 1000)
            agree = (mosaic.rgb[..., 0] > 100) == checkerboard(X, Y)
            self.assertGreater(agree[away_from_borders & mosaic.filled].mean(), 0.995)
            np.testing.assert_allclose(P[:, 2], 0.0, atol=1e-6)

    def test_mosaic_modes(self):
        g = GridSpec.from_bounds(0, 2, 0, 1, 1.0)
        for mode, lowest, highest in (("nadir", 100, 100), ("latest", 50, 50), ("blend", 51, 199)):
            m = Orthomosaic(g, mode)
            m.add_samples([0.5, 0.5], [0.5, 0.5], [[100, 0, 0], [200, 0, 0]], [0.9, 0.5])
            m.add_samples([0.5], [0.5], [[50, 0, 0]], [0.6])
            self.assertTrue(lowest <= m.rgb[0, 0, 0] <= highest, mode)
            self.assertTrue(m.filled[0, 0] and not m.filled[0, 1])

    def test_geolocation_depth_and_map(self):
        cam = nadir_cam(1.0, 2.0, 12.0, yaw=0.3, roll=0.03, pitch=0.06)
        obj = np.array([3.0, 0.5, 0.0])
        u, v, _ = cam.project([obj])
        x, y = u[0] + 0.5, v[0] + 0.5  # boxes are in continuous coordinates
        box = (x - 10, y - 8, x + 10, y + 8)
        _, depth = view_of_ground(cam)
        flat = filled_map(self.grid, lambda X, Y: 0.0 * X)
        cases = (
            ("depth", Geolocator(None, 0.0, "center"), depth),
            ("map", Geolocator(flat, 5.0, "center"), None),  # the map counts, not the wrong ground_z
            ("plane", Geolocator(None, 0.0, "center"), None),
        )
        for method, geolocator, frame_depth in cases:
            result = geolocator.locate(box, cam, frame_depth)
            self.assertEqual(result["method"], method)
            np.testing.assert_allclose(result["xyz"], obj, atol=0.02)

    def test_depth_of_the_drone_itself_is_ignored(self):
        cam = nadir_cam(0.0, 0.0, 8.0)
        rgb, depth = render_checkerboard(cam)
        rgb[:40, :] = (0, 255, 0)  # a green landing leg across the top of the image, 0.2 m away
        depth[:40, :] = 0.2
        mosaic = Orthomosaic(self.grid, "nadir")
        n, P = mosaic.add_camera_frame(cam, rgb, depth, None, 0.0)
        self.assertGreater(n, 1000)
        green = (mosaic.rgb[..., 1] > 200) & (mosaic.rgb[..., 0] < 50)
        self.assertEqual(int(green.sum()), 0)
        np.testing.assert_allclose(P[:, 2], 0.0, atol=1e-6)
        # a box on the leg is located on the ground plane instead
        u, _, _ = cam.project([[0.0, 2.0, 0.0]])
        result = Geolocator(None, 0.0, "center").locate((u[0] - 5, 5, u[0] + 5, 15), cam, depth)
        self.assertEqual(result["method"], "plane")


class TestTracker(unittest.TestCase):
    def test_merge_same_class_within_radius(self):
        tr = ObjectTracker(merge_radius=1.5, min_hits=2)
        rng = np.random.default_rng(0)
        for k in range(10):
            tr.update(
                [
                    {"cls": "car", "xyz": np.array([5, 5, 0]) + rng.normal(0, 0.2, 3), "conf": 0.8, "t": k},
                    {"cls": "car", "xyz": np.array([5, 8, 0]) + rng.normal(0, 0.2, 3), "conf": 0.7, "t": k},
                    {"cls": "person", "xyz": np.array([5.3, 5.2, 0]), "conf": 0.9, "t": k},
                ]
            )
        self.assertEqual(len(tr.objects), 3)
        car = min((ob for ob in tr.objects if ob.cls == "car"), key=lambda ob: ob.pos[1])
        np.testing.assert_allclose(car.pos[:2], [5, 5], atol=0.2)
        self.assertEqual(car.hits, 10)
        self.assertEqual((car.first_seen, car.last_seen), (0, 9))
        self.assertEqual(len(tr.confirmed()), 3)

    def test_two_objects_in_one_frame_are_not_merged(self):
        tr = ObjectTracker(merge_radius=2.0)
        for xs in ((0, 1.2), (0.1, 1.1)):
            tr.update([{"cls": "person", "xyz": [x, 0, 0], "conf": 0.9} for x in xs])
        self.assertEqual(len(tr.objects), 2)


class TestScores(unittest.TestCase):
    def test_precision_recall_error(self):
        pins = [
            {"class": "car", "x": 1.1, "y": 0, "z": 0},
            {"class": "car", "x": 9, "y": 9, "z": 0},  # false alarm
            {"class": "tent", "x": 5, "y": 5.2, "z": 1},
        ]
        truth = [
            {"class": "car", "pos": [1, 0, 0]},
            {"class": "tent", "pos": [5, 5, 0]},
            {"class": "person", "pos": [0, 9, 0]},
        ]
        e = evaluate_detections(pins, truth, 2.0)
        self.assertEqual((e["tp"], e["fp"], e["fn"]), (2, 1, 1))
        self.assertAlmostEqual(e["precision"], 2 / 3)
        self.assertAlmostEqual(e["recall"], 2 / 3)
        self.assertAlmostEqual(e["mean_err_xy_m"], 0.15)

    def test_path_length(self):
        self.assertEqual(path_length([[0, 0], [3, 4], [3, 5]]), 6.0)

    def test_terrain_errors_and_steps(self):
        truth = np.zeros((20, 20))
        truth[:, 10:] = 2.0  # a wall between columns 9 and 10
        est = truth + 0.01
        est[:, 9] = 1.0
        est[0, 0] = np.nan  # not mapped
        mask = np.ones_like(truth, bool)
        mask[-1] = False
        e = terrain_error(est, truth, mask)
        self.assertEqual(e["all"]["cells"], 19 * 20 - 1)
        self.assertGreater(e["all"]["rmse_m"], 0.1)
        # without the columns next to the wall only the offset of 1 cm is left
        self.assertAlmostEqual(e["smooth"]["rmse_m"], 0.01, places=6)
        self.assertAlmostEqual(e["smooth"]["bias_m"], 0.01, places=6)
        self.assertEqual(e["smooth"]["cells"], 19 * 18 - 1)
