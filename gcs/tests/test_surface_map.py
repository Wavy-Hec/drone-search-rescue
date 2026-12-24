"""The surface map, the height map from the camera depth: a box on flat ground, and the files in the report."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from drone_gcs import protocol as P
from drone_gcs.geometry import C_BODY_TO_NADIR_CAM, PinholeCamera
from drone_gcs.report import write_report
from drone_gcs.state import GCSConfig, GCSState

from ._util import rmtree, short_tmpdir

AREA = {"x_min": -6.0, "x_max": 6.0, "y_min": -6.0, "y_max": 6.0}
BOX = (1.0, 3.0, -1.0, 1.0)  # x_min, x_max, y_min, y_max of a box on the ground [m]
BOX_TOP = 1.0  # [m]
W, H = 160, 120
K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])


def msg(mtype, fields, arrays=None):
    return P.decode_bytes(P.encode_bytes(mtype, fields, arrays))


def camera_above_box(z, yaw):
    """A camera looking straight down from ``z`` [m] over the centre of the box."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ C_BODY_TO_NADIR_CAM
    return PinholeCamera(K, W, H, R, [0.5 * (BOX[0] + BOX[1]), 0.5 * (BOX[2] + BOX[3]), z])


def render_depth(cam):
    """Depth image [m] of the box on the ground. From above its centre no ray meets a side of the box."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = cam.rays(u.ravel(), v.ravel())
    d_top = (BOX_TOP - cam.t[2]) / rays[:, 2]
    top = cam.t + d_top[:, None] * rays
    on_box = (top[:, 0] >= BOX[0]) & (top[:, 0] <= BOX[1]) & (top[:, 1] >= BOX[2]) & (top[:, 1] <= BOX[3])
    d_ground = (0.0 - cam.t[2]) / rays[:, 2]
    return np.where(on_box, d_top, d_ground).reshape(H, W).astype(np.float32)


def fly(cfg=None, depth=True, **mission):
    """The state after a scan of the flat ground and two camera frames of the box."""
    st = GCSState(cfg)
    st.apply(msg(P.MISSION, {"area": AREA, "resolution": 0.25, "mission_id": "s1", "name": "unit", **mission}))
    xs = np.arange(-6.0, 6.0 + 1e-6, 0.25)
    X, Y = np.meshgrid(xs, xs)
    ground = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]).astype(np.float32)
    st.apply(msg(P.SCAN, {"t": 0.0}, {"points": ground}))
    for k, (z, yaw) in enumerate(((8.0, 0.0), (9.0, 0.6))):
        cam = camera_above_box(z, yaw)
        fields = {"t": 1.0 + k, "K": K.tolist(), "pos": cam.t.tolist(), "quat": cam.quat.tolist(), "frame_id": k}
        arrays = {"rgb": np.full((H, W, 3), 90, np.uint8)}
        if depth:
            arrays["depth"] = render_depth(cam)
        st.apply(msg(P.CAMERA, fields, arrays))
    assert not st.errors, st.last_error
    return st


def cells_by_distance_to_box(grid):
    """Masks of the cells completely on the box and completely beside it. The others are centred on its edge."""
    xs, ys = np.meshgrid(*grid.cell_centers())
    d = np.maximum.reduce([BOX[0] - xs, xs - BOX[1], BOX[2] - ys, ys - BOX[3]])  # negative inside the box
    return d < -0.5 * grid.resolution, d > 0.5 * grid.resolution


class TestSurfaceMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = fly(seed=3, terrain_seed=7)

    def test_depth_image_of_the_test_scene(self):
        depth = render_depth(camera_above_box(8.0, 0.0))
        self.assertEqual((float(depth[60, 80]), float(depth[0, 0])), (7.0, 8.0))  # box top, ground

    def test_elevation_map_stays_at_the_ground(self):
        el = self.state.elevation
        self.assertEqual(el.n_points, 49 * 49)  # the scan only
        self.assertEqual(float(np.nanmax(el.max())), 0.0)
        on_box, _ = cells_by_distance_to_box(self.state.grid)
        np.testing.assert_array_equal(el.max()[on_box], 0.0)

    def test_surface_map_shows_the_box(self):
        st = self.state
        self.assertEqual(st.surface.grid, st.grid)
        on_box, off_box = cells_by_distance_to_box(st.grid)
        self.assertEqual(int(on_box.sum()), 7 * 7)
        top = st.surface.max()
        self.assertTrue(np.isfinite(top[on_box]).all())
        np.testing.assert_allclose(top[on_box], BOX_TOP, atol=0.02)
        np.testing.assert_allclose(st.surface.mean()[on_box], BOX_TOP, atol=0.02)
        seen_ground = off_box & st.surface.known
        self.assertGreater(int(seen_ground.sum()), 1500)  # the frame from 8 m covers about 51 x 38 cells
        np.testing.assert_allclose(top[seen_ground], 0.0, atol=0.02)
        edge = ~on_box & ~off_box  # these cells hold a strip of the top
        self.assertEqual(int(edge.sum()), 9 * 9 - 7 * 7)
        np.testing.assert_allclose(top[edge], BOX_TOP, atol=0.02)
        raised = (top - st.elevation.mean()) > 0.2
        self.assertTrue(raised[on_box].all())
        self.assertFalse(raised[off_box].any())

    def test_frames_without_depth_add_nothing(self):
        st = fly(depth=False)
        self.assertEqual(st.surface.n_points, 0)
        self.assertGreater(st.mosaic.n_frames, 0)

    def test_switched_off(self):
        st = fly(GCSConfig(surface_map=False))
        self.assertIsNone(st.surface)
        self.assertEqual(float(np.nanmax(st.elevation.max())), 0.0)

    def test_depth_elevation_option_still_feeds_the_elevation_map(self):
        st = fly(GCSConfig(depth_elevation=True))
        on_box, _ = cells_by_distance_to_box(st.grid)
        np.testing.assert_allclose(st.elevation.max()[on_box], BOX_TOP, atol=0.02)
        np.testing.assert_allclose(st.surface.max()[on_box], BOX_TOP, atol=0.02)

    def test_a_new_mission_starts_an_empty_surface_map(self):
        st = fly()
        st.apply(msg(P.MISSION, {"area": AREA, "resolution": 0.5, "mission_id": "s2"}))
        self.assertEqual((st.surface.n_points, st.surface.grid), (0, st.grid))


class TestReport(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(short_tmpdir("dgcs_surf"))
        self.addCleanup(rmtree, self.tmp)

    def test_surface_files(self):
        st = fly()
        # one more point half a metre above the ground, where the highest point and the mean then differ
        ix, iy, _ = st.grid.cell_index(-2.0, 3.0)
        n = int(st.surface.count[iy, ix])
        self.assertGreater(n, 0)
        st.surface.add_points([[-2.0, 3.0, 0.5]])
        summary = write_report(st, self.tmp / "run", map_size=300)
        maps = self.tmp / "run" / "maps"
        top, mean, count = (np.load(maps / f"surface_{name}.npy") for name in ("max", "mean", "count"))
        for a in (top, mean, count):
            self.assertEqual(a.shape, st.grid.shape)
            self.assertEqual(a.shape, np.load(maps / "elevation_mean.npy").shape)
        self.assertEqual((top.dtype, mean.dtype, count.dtype), (np.float32, np.float32, np.int32))
        np.testing.assert_array_equal(np.isnan(top), count == 0)
        np.testing.assert_array_equal(np.isnan(mean), count == 0)
        self.assertEqual(int(count.sum()), st.surface.n_points)
        on_box, off_box = cells_by_distance_to_box(st.grid)
        np.testing.assert_allclose(top[on_box], BOX_TOP, atol=0.02)
        beside = off_box & (count > 0)
        beside[iy, ix] = False
        np.testing.assert_allclose(top[beside], 0.0, atol=0.02)
        self.assertEqual(int(count[iy, ix]), n + 1)
        self.assertAlmostEqual(float(top[iy, ix]), 0.5, places=6)
        self.assertAlmostEqual(float(mean[iy, ix]), 0.5 / (n + 1), places=6)
        self.assertEqual(summary["coverage"]["surface_cells"], int((count > 0).sum()))
        self.assertGreater(summary["coverage"]["surface_cells"], 1500)
        for name in ("surface_max.npy", "surface_mean.npy", "surface_count.npy"):
            self.assertIn(f"maps/{name}", summary["files"])
        self.assertIn("surface_*.npy", json.loads((maps / "grid.json").read_text())["note"])

    def test_no_surface_files_without_depth_points(self):
        for k, st in enumerate((fly(GCSConfig(surface_map=False)), fly(depth=False))):
            run = self.tmp / f"run{k}"
            summary = write_report(st, run, map_size=300)
            self.assertEqual(sorted(p.name for p in (run / "maps").glob("surface*")), [])
            self.assertEqual(summary["coverage"]["surface_cells"], 0)
            self.assertNotIn("surface", json.loads((run / "maps" / "grid.json").read_text())["note"])
            self.assertTrue((run / "maps" / "elevation_mean.npy").exists())

    def test_seeds_of_the_mission(self):
        cases = (
            (fly(seed=3, terrain_seed=7), (3, 7)),
            (fly(seed=4), (4, None)),  # the standard terrain
            (fly(), (None, None)),
            (GCSState(), (None, None)),  # no MISSION at all
        )
        for k, (st, seeds) in enumerate(cases):
            run = self.tmp / f"run{k}"
            mission = write_report(st, run, map_size=300)["mission"]
            self.assertEqual((mission["seed"], mission["terrain_seed"]), seeds)
            saved = json.loads((run / "summary.json").read_text())["mission"]
            self.assertEqual((saved["seed"], saved["terrain_seed"]), seeds)
