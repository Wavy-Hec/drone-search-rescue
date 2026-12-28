"""The program that looks for people in the pictures of another one, with a stand-in for Ultralytics."""

import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from subprocess import PIPE

import numpy as np

from drone_gcs.detector import COCO_WEIGHTS

from ._util import ROOT, rmtree, short_tmpdir

WIDTH, HEIGHT = 200, 120  # [px]

# Finds one person, in a box around everything red. Like the real package it takes BGR, and prints to stdout. Here its
# C++ code does so, too.
FAKE_ULTRALYTICS = """
import json, os, sys
from types import SimpleNamespace
import numpy as np

print("Ultralytics is here")

class YOLO:
    names = {0: "person", 2: "car"}

    def __init__(self, weights, task):
        pass

    def predict(self, picture, **settings):
        print("0: 120x200, 1 ms")
        os.write(1, b"CUDA is busy\\n")
        print(json.dumps({k: settings[k] for k in ("conf", "imgsz", "classes")}), file=sys.stderr)
        y, x = np.nonzero(picture[..., 2] > 200)
        box = [[x.min(), y.min(), x.max() + 1, y.max() + 1]] if len(x) else []
        values = dict(xyxy=np.array(box, float), conf=np.full(len(box), 0.75), cls=np.zeros(len(box)))
        return [SimpleNamespace(boxes=SimpleNamespace(**values))]
"""


def picture(*box: int) -> bytes:
    """A grey one with a red box ``x1, y1, x2, y2`` in it, or without."""
    rgb = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    if box:
        x1, y1, x2, y2 = box
        rgb[y1:y2, x1:x2] = (220, 30, 30)
    return rgb.tobytes()


COMMAND = [sys.executable, ROOT / "scripts" / "find_people.py", "--device", "cpu"]


def run(pictures: bytes, width: int, height: int, *options, **environment: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*COMMAND, "--size", str(width), str(height), *options],
        input=pictures,
        capture_output=True,
        timeout=300,
        env={**os.environ, **environment},
    )


class FindPeople(unittest.TestCase):
    def setUp(self):
        self.folder = Path(short_tmpdir())
        self.addCleanup(rmtree, self.folder)
        (self.folder / "ultralytics.py").write_text(FAKE_ULTRALYTICS)
        self.weights = self.folder / "weights.pt"
        self.weights.touch()

    def run_on(self, pictures: bytes) -> subprocess.CompletedProcess:
        return run(pictures, WIDTH, HEIGHT, "--weights", self.weights, PYTHONPATH=str(self.folder))

    def test_a_line_for_every_picture_and_nothing_else(self):
        done = self.run_on(picture() + picture(20, 30, 60, 100) + picture(0, 0, 5, 5))
        self.assertEqual(done.returncode, 0, done.stderr.decode())
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers, [[], [[20.0, 30.0, 60.0, 100.0, 0.75]], [[0.0, 0.0, 5.0, 5.0, 0.75]]])

    def test_the_detector_also_tells_what_it_is_hardly_sure_about(self):
        messages = self.run_on(picture()).stderr.splitlines()
        settings = {"conf": 0.15, "imgsz": 224, "classes": [0]}  # the next multiple of 32, and people
        self.assertEqual(json.loads(messages[-1]), settings)
        self.assertTrue(any(b"YOLO weights.pt on cpu" in line for line in messages), messages)

    def test_the_answer_comes_at_once(self):
        """The robot waits for it before it takes the next picture."""
        environment = {**os.environ, "PYTHONPATH": str(self.folder)}
        environment.pop("PYTHONUNBUFFERED", None)
        command = [*COMMAND, "--size", str(WIDTH), str(HEIGHT), "--weights", self.weights]
        with subprocess.Popen(command, stdin=PIPE, stdout=PIPE, stderr=subprocess.DEVNULL, env=environment) as program:
            alarm = threading.Timer(20.0, program.kill)
            alarm.start()
            program.stdin.write(picture())
            program.stdin.flush()
            self.assertEqual(program.stdout.readline(), b"[]\n")
            alarm.cancel()

    def test_half_a_picture_is_the_end(self):
        done = self.run_on(picture() + picture()[: WIDTH * HEIGHT])
        self.assertEqual((done.returncode, done.stdout), (0, b"[]\n"))

    def test_missing_weights_are_reported(self):
        self.weights.unlink()
        done = self.run_on(picture())
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(done.stdout, b"")
        self.assertIn(b"weights.pt", done.stderr)

    @unittest.skipUnless(COCO_WEIGHTS.is_file(), "COCO YOLO weights not found")
    def test_people_in_a_real_picture(self):
        try:
            import ultralytics
        except ImportError:
            self.skipTest("ultralytics not installed")
        import cv2

        bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))[..., ::-1]
        done = run(bus.tobytes(), bus.shape[1], bus.shape[0])
        self.assertEqual(done.returncode, 0, done.stderr.decode())
        (people,) = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertGreaterEqual(sum(score > 0.5 for *_, score in people), 3)


if __name__ == "__main__":
    unittest.main()
