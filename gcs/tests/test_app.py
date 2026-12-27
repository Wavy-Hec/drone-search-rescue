"""The station without a window: keys, mission changes, detections, what the report says, video timing."""

import contextlib
import io
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from drone_gcs import protocol as P
from drone_gcs.app import AppConfig, GCSApp, decode_key, link_label
from drone_gcs.detector import Detection, DetectorWorker
from drone_gcs.state import GCSConfig, GCSState
from drone_gcs.video import VideoRecorder

from ._missions import run_app
from ._util import rmtree, short_tmpdir

AREA = {"x_min": -10.0, "x_max": 10.0, "y_min": -10.0, "y_max": 10.0}
K = [[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]]
BLACK = np.zeros((48, 64, 3), np.uint8)


def msg(mtype, fields, arrays=None):
    return P.decode_bytes(P.encode_bytes(mtype, fields, arrays))


def mission(mid):
    return msg(P.MISSION, {"area": AREA, "resolution": 0.5, "mission_id": mid, "name": mid})


def telemetry(t, mid=None):
    fields = {"t": t, "pos": [0.0, 0.0, 5.0], "quat": [1, 0, 0, 0]}
    if mid is not None:
        fields["mission_id"] = mid
    return msg(P.TELEMETRY, fields)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(short_tmpdir("dgcs_app"))
        self.addCleanup(rmtree, self.tmp)

    def config(self, **cfg):
        return AppConfig(addr=f"unix:{self.tmp}/a.sock", out_dir=self.tmp, name="run", **cfg)

    def app(self, **cfg):
        return GCSApp(self.config(**cfg))


class TestKeys(TempDirTest):
    def test_decode_key(self):
        # Qt sends arrows, Home, ... as X keysyms whose low byte is a letter
        for code in (0xFF51, 0xFF52, 0xFF53, 0xFF54, 0xFF50, 0xFFBE, 0xFFFF, 13, -1):
            self.assertIsNone(decode_key(code), hex(code))
        self.assertEqual(decode_key(0x6D), "m")
        self.assertEqual(decode_key(0x4D), "m")  # Shift or Caps Lock
        self.assertEqual(decode_key(27), "esc")
        # GTK puts the modifiers in the bits from 16 on, here Num Lock
        self.assertEqual(decode_key(0x10006D), "m")
        self.assertEqual(decode_key(0x10001B), "esc")
        self.assertIsNone(decode_key(0x10FF51))

    def test_arrow_keys_do_not_quit_or_screenshot(self):
        app = self.app(headless=True)
        canvas = np.zeros((10, 10, 3), np.uint8)
        for code in (0xFF51, 0xFF53, 0xFF52, 0xFF54):  # the low bytes of Left and Right are "Q" and "S"
            app.handle_key(code, canvas)
        self.assertIsNone(app.quit_reason)
        self.assertEqual(app.shots, 0)
        app.handle_key(ord("m"), canvas)
        self.assertEqual(app.ui["layer"], "photo")
        app.handle_key(27, canvas)
        self.assertEqual(app.quit_reason, "user (esc)")

    def test_link_label_hides_the_socket_directory(self):
        self.assertEqual(link_label("unix:/run/user/1000/drone_gcs.sock"), "unix:drone_gcs.sock")
        self.assertEqual(link_label("tcp://127.0.0.1:47800"), "tcp://127.0.0.1:47800")


class TestMissionScope(unittest.TestCase):
    def test_data_and_end_of_another_mission_are_ignored(self):
        st = GCSState()
        st.apply(mission("A"))
        st.apply(telemetry(1.0, "A"))
        st.apply(telemetry(1.1))  # without a mission_id: accepted
        self.assertEqual(st.counts[P.TELEMETRY], 2)
        st.apply(mission("B"))
        st.apply(telemetry(2.0, "A"))
        st.apply(msg(P.END, {"reason": "complete", "mission_id": "A"}))
        self.assertEqual(st.counts[P.TELEMETRY], 2)
        self.assertFalse(st.ended)
        self.assertEqual(dict(st.stale), {"A": 2})
        st.apply(msg(P.END, {"reason": "complete", "mission_id": "B"}))
        self.assertTrue(st.ended)

    def test_new_mission_clears_the_previous_end(self):
        st = GCSState()
        st.apply(mission("A"))
        st.apply(msg(P.END, {"reason": "aborted", "t": 30.0}))  # ended without any data
        self.assertTrue(st.ended)
        st.apply(mission("B"))
        self.assertFalse(st.ended)
        st.apply(telemetry(0.5))
        self.assertAlmostEqual(st.mission_time, 0.0)  # the clock of B, not of A
        self.assertEqual(st.end_reason, "")


class FinishedWork:
    """A detector worker with one result ready."""

    def __init__(self, *result):
        self.results = [result]

    def poll(self):
        out, self.results = self.results, []
        return out


class TestRollover(TempDirTest):
    def test_rollover_keeps_ground_truth_and_drops_stale_detections(self):
        app = self.app(headless=True)
        old = app.state
        old.apply(mission("A"))
        old.apply(msg(P.GT_OBJECTS, {"objects": [{"id": 0, "class": "car", "pos": [1.0, 2.0, 0.0]}]}))
        hello = msg(P.HELLO, {"name": "sim"})
        hello.conn_id = 1
        old.apply(hello)
        old.apply(telemetry(1.0, "A"))
        fields = {"t": 1.0, "K": K, "pos": [0, 0, 5.0], "quat": [0, 1, 0, 0], "mission_id": "A"}
        frame = old.apply(msg(P.CAMERA, fields, {"rgb": BLACK}))
        self.assertIsNotNone(frame)

        app._rollover()
        self.assertTrue((self.tmp / "run" / "mission1_A" / "summary.json").exists())
        new = app.state
        self.assertIsNot(new, old)
        self.assertEqual(new.gt_objects, old.gt_objects)
        self.assertIs(new.gt_terrain, old.gt_terrain)
        self.assertEqual(new.senders, old.senders)
        self.assertEqual(app.gen, 1)

        new.apply(mission("B"))
        new.apply(telemetry(0.1, "B"))
        # a frame of mission A whose detections finish now is not put on the map of B
        car = Detection(0, "car", 0.9, (20.0, 14.0, 44.0, 34.0))
        for gen, expected in ((0, 0), (1, 1)):
            app.worker = FinishedWork((gen, frame), [car], 5.0)
            app._apply_detector_results()
            self.assertEqual(new.tracker.n_detections, expected)


class TestWindow(TempDirTest):
    def test_the_window_gets_everything_it_asks_for(self):
        app = self.app(detector="blob", headless=True)
        app._init_detector()
        self.addCleanup(app.worker.close)
        app.handle_message(mission("A"))
        app.handle_message(telemetry(1.0, "A"))
        ui = app.ui_dict()
        self.assertEqual(ui["detector"]["name"], app.detector_desc)
        app.dashboard.render(app.state, ui)

    def test_without_a_screen_the_station_ends_by_itself(self):
        app = self.app()  # not headless: it wants a window
        with mock.patch.dict(os.environ):
            os.environ.pop("DISPLAY", None)
            os.environ.pop("WAYLAND_DISPLAY", None)
            app._init_window()
        self.assertTrue(app.exit_on_end)
        app.window = "drone_gcs"
        self.assertFalse(app.exit_on_end)
        self.assertFalse(self.app(headless=True, exit_on_end=False).exit_on_end)  # --stay


class BreaksDown:
    """A detector that sees one person in each of its first ``n_good`` frames and fails after that."""

    def __init__(self, n_good):
        self.n_left = n_good

    def detect(self, rgb):
        self.n_left -= 1
        if self.n_left < 0:
            raise RuntimeError("CUDA out of memory")
        return [Detection(0, "person", 0.9, (28.0, 20.0, 36.0, 28.0))]


class TestDetectorFailure(TempDirTest):
    def test_a_detector_that_breaks_down_is_reported_and_takes_nobody_away(self):
        app = self.app(detector="blob", headless=True, gcs=GCSConfig(min_rate=0.2))
        app._init_detector()
        app.worker.detector = BreaksDown(3)
        app.handle_message(mission("A"))
        app.handle_message(telemetry(0.0, "A"))
        depth = np.full((48, 64), 8.0, np.float32)
        with self.assertLogs("drone_gcs.detector", "ERROR") as log:
            for t in range(30):
                fields = {"t": float(t), "K": K, "pos": [0.0, 0.0, 8.0], "quat": [0, 1, 0, 0]}
                app.handle_message(msg(P.CAMERA, fields, {"rgb": BLACK, "depth": depth}))
                app.worker.wait_idle(5.0)
                app._apply_detector_results()
        self.assertEqual(len(log.output), 1)  # once, not for every frame
        self.assertIn("RuntimeError: CUDA out of memory", log.output[0])
        # a frame without a result is not a frame without people: 3 of 3, not 3 of 30
        self.assertEqual([(ob.cls, ob.hits, ob.views) for ob in app.state.tracker.confirmed()], [("person", 3, 3)])

        self.assertEqual(app.dashboard._detector_cell(app.ui_dict()["detector"])[1], "27 failed")
        app.finish()
        station = json.loads((app.run_dir / "summary.json").read_text())["gcs"]
        self.assertEqual((station["detector_frames"], station["detector_failed_frames"]), (3, 27))
        self.assertEqual(station["detector_error"], "RuntimeError: CUDA out of memory")
        warning = "the detector failed on 27 of 30 images (RuntimeError: CUDA out of memory)"
        self.assertIn(warning, (app.run_dir / "report.md").read_text())

    def test_a_report_without_a_detector_says_so(self):
        """Otherwise "0 found" reads as if nobody were there."""
        weights = str(self.tmp / "missing.pt")
        for detector, warned in (("yolo", True), ("none", True), ("gt", False)):
            cfg = self.config(detector=detector, weights=weights, headless=True, video=False, max_time=0.0)
            with self.subTest(detector=detector), contextlib.redirect_stdout(io.StringIO()) as terminal:
                app, _ = run_app(cfg)
                self.assertEqual("no detector ran (" in (app.run_dir / "report.md").read_text(), warned)
                self.assertEqual("no detector ran (" in terminal.getvalue(), warned)


class TestReport(TempDirTest):
    def test_a_report_that_cannot_be_written_is_an_error(self):
        """scripts/run_demo.sh would otherwise print the path of a report that is not there."""
        app = self.app(detector="none", headless=True, video=False, max_time=0.0)
        (app.run_dir / "summary.json").mkdir()  # in the way of the file
        with mock.patch.object(app, "_install_signals"), self.assertRaises(IsADirectoryError):
            app.run()


class TestSimulatorBoxes(TempDirTest):
    def test_gt_detector_maps_the_boxes_sent_with_each_frame(self):
        app = self.app(detector="gt")
        app._init_detector()
        self.assertIsNone(app.worker)
        self.assertTrue(app.ui_dict()["detector"]["on"])
        app.handle_message(mission("A"))
        app.handle_message(telemetry(1.0, "A"))
        # looking down from 10 m above (2, 3): a box around the image centre is the point below
        boxes = [{"class": "person", "box": [28.0, 20.0, 36.0, 28.0]}, {"class": None, "box": [0, 0, 4, 4]}]
        depth = np.full((48, 64), 10.0, np.float32)
        for t in (1.0, 2.0):
            fields = {"t": t, "K": K, "pos": [2.0, 3.0, 10.0], "quat": [0, 1, 0, 0], "gt_boxes": boxes}
            app.handle_message(msg(P.CAMERA, fields, {"rgb": BLACK, "depth": depth}))
        objects = app.state.tracker.confirmed()
        self.assertEqual([ob.cls for ob in objects], ["person"])
        np.testing.assert_allclose(objects[0].pos, [2.0, 3.0, 0.0], atol=1e-6)


class TestDetectorWorker(unittest.TestCase):
    def test_every_drone_gets_detection(self):
        class Slow:
            def detect(self, rgb):
                time.sleep(0.02)
                return []

        worker = DetectorWorker(Slow())
        img = np.zeros((2, 2, 3), np.uint8)
        done = []
        for i in range(40):  # two drones send frames faster than the detector runs
            worker.submit(img, (0, i), key=0)
            worker.submit(img, (1, i), key=1)
            time.sleep(0.01)
            done += [r[0] for r in worker.poll()]
        t0 = time.monotonic()
        while worker.busy and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        time.sleep(0.05)
        done += [r[0] for r in worker.poll()]
        worker.close()
        per_drone = [sum(drone == d for drone, _ in done) for d in (0, 1)]
        self.assertGreaterEqual(min(per_drone), 4)
        self.assertLessEqual(abs(per_drone[0] - per_drone[1]), 1)  # served in turn
        self.assertIn((0, 39), done)  # the newest frame of each drone is processed
        self.assertIn((1, 39), done)
        self.assertGreater(worker.n_dropped, 0)


class TestVideoRecorder(TempDirTest):
    def test_stall_keeps_real_time(self):
        rec = VideoRecorder(self.tmp / "v.mp4", 10.0, (64, 48), transcode=False)
        rec.write(BLACK, 100.0)
        rec.write(BLACK, 102.0)  # 2 s late: the frame is repeated
        self.assertEqual(rec.frames, 21)
        rec.write(BLACK, 132.0)  # 30 s late: at most 5 s are filled
        self.assertEqual(rec.frames, 71)
        self.assertAlmostEqual(rec.lost_s, 25.0, places=6)
        rec.write(BLACK, 132.1)
        self.assertEqual(rec.frames, 72)
        cap = cv2.VideoCapture(str(rec.close()))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self.assertEqual(n, 72)

    def test_frames_csv_gives_the_sim_time_of_every_frame(self):
        rec = VideoRecorder(self.tmp / "dashboard.mp4", 10.0, (64, 48), transcode=False)
        rec.write(BLACK, 0.0)  # before the first message
        rec.write(BLACK, 0.1, 3.25)
        rec.write(BLACK, 0.3, 3.5)  # late: repeated with its time
        rec.close()
        lines = (self.tmp / "dashboard_frames.csv").read_text().splitlines()
        self.assertEqual(lines, ["frame,sim_t", "0,", "1,3.25", "2,3.50", "3,3.50"])
