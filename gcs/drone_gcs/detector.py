"""The detectors, and the thread that keeps them off the UI loop.

A detector takes RGB images. Its boxes are (x1, y1, x2, y2) in continuous pixel coordinates: pixel u spans [u, u + 1).
"""

from __future__ import annotations

import collections
import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

log = logging.getLogger("drone_gcs.detector")

MODELS_DIR = Path(os.environ.get("DRONE_GCS_MODELS") or Path(__file__).resolve().parents[1] / "models").expanduser()
COCO_WEIGHTS = MODELS_DIR / "yolo26n.pt"  # as Ultralytics publishes it, with the COCO classes
SAR_WEIGHTS = MODELS_DIR / "drone_sar_yolo26n.pt"  # fine-tuned on simulator images of the site
AUTO_GPU_MIN_FREE_MIB = 2048


def default_weights() -> Path:
    """``$DRONE_GCS_WEIGHTS``, else the fine-tuned model if it is there, else the COCO model."""
    env = os.environ.get("DRONE_GCS_WEIGHTS")
    if env:
        return Path(env).expanduser()
    return SAR_WEIGHTS if SAR_WEIGHTS.is_file() else COCO_WEIGHTS


@dataclass
class Detection:
    """One detected object."""

    cls_id: int
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 [px]

    def to_dict(self) -> dict:
        """As it is written to JSON."""
        return {
            "class": self.cls,
            "class_id": self.cls_id,
            "conf": round(self.conf, 4),
            "box": [round(b, 1) for b in self.box],
        }


class Detector(Protocol):
    """What the ground station needs of a detector."""

    def describe(self) -> str:
        """One line for the dashboard and the log."""

    def warmup(self) -> None:
        """Make the first real frame as fast as the others."""

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """The objects in an RGB image (H, W, 3) uint8."""


def _gpu_free_mib() -> int | None:
    """Free memory of the first GPU, asked from nvidia-smi because CUDA itself would take some; None if unknown."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )  # fmt: skip
        return int(r.stdout.strip().splitlines()[0]) if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def resolve_device(device: str) -> tuple[str, str]:
    """The device to use and the reason. "auto" takes the GPU only while enough of its memory is free: it is shared
    with the simulator, and the CPU is fast enough for a 5-10 Hz camera."""
    if device != "auto":
        return device, ""
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return "cpu", "auto: no CUDA device"
    free = _gpu_free_mib()
    if free is None:
        return "cpu", "auto: GPU busy (unknown free)"
    if free < AUTO_GPU_MIN_FREE_MIB:
        return "cpu", f"auto: GPU busy ({free} MiB free)"
    return "cuda:0", f"auto: {free} MiB free on the GPU"


def _parse_class_map(text: str | None) -> dict[str, str | None]:
    """``"truck=car,bench="`` -> ``{"truck": "car", "bench": None}``, where None drops the class."""
    pairs = [part.split("=", 1) for part in (text or "").split(",") if "=" in part]
    return {name.strip(): new_name.strip() or None for name, new_name in pairs}


class YoloDetector:
    """Ultralytics YOLO (AGPL-3.0). ``classes`` are the names to keep, ``class_map`` renames or drops classes."""

    def __init__(
        self,
        weights: str | os.PathLike | None = None,
        device: str = "cpu",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        classes: str | None = None,
        class_map: str | None = None,
    ):
        os.environ.setdefault("YOLO_OFFLINE", "1")  # no update checks and no analytics
        os.environ.setdefault("YOLO_VERBOSE", "False")
        from ultralytics import YOLO  # noqa: PLC0415  (heavy, optional)

        self.weights = str(Path(weights).expanduser() if weights else default_weights())
        if not Path(self.weights).exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        self.model = YOLO(self.weights, task="detect")
        self.names = {int(k): str(v) for k, v in dict(self.model.names).items()}
        self.device, note = resolve_device(device)
        if note:
            log.info("YOLO device %s (%s)", self.device, note)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.class_map = _parse_class_map(class_map)
        self.class_ids, self.ignored_classes = self._class_filter(classes)

    def _class_filter(self, classes: str | None) -> tuple[list[int] | None, list[str]]:
        """Ids of the ``classes`` to keep (None: all) and the names the model does not know.

        A name may be the model's or the one ``class_map`` gives: ``--classes car --class-map truck=car`` keeps cars
        and trucks. When nothing would be left this raises, so that a typo does not silently drop every detection.
        """
        wanted = {c.strip() for c in (classes or "").split(",") if c.strip()}
        if not wanted:
            return None, []
        mapped = {i: self.class_map.get(name, name) for i, name in self.names.items()}
        ids = sorted(i for i, name in mapped.items() if name is not None and wanted & {name, self.names[i]})
        known = set(self.names.values()) | {name for name in mapped.values() if name is not None}
        unknown = sorted(wanted - known)
        if ids and not unknown:
            return ids, []
        problem = "keeps no class (all dropped by --class-map)"
        if unknown:
            problem = f"has no class {', '.join(repr(name) for name in unknown)}"
        message = f"--classes {','.join(sorted(wanted))}: {Path(self.weights).name} {problem}. "
        message += f"Classes: {', '.join(sorted(known))}"
        if not ids:
            raise ValueError(message)
        log.warning("%s; ignoring %s", message, ", ".join(unknown))
        return ids, unknown

    def describe(self) -> str:
        text = f"YOLO {Path(self.weights).name} on {self.device}"
        text += f" (conf {self.conf:.2f}, iou {self.iou:.2f}, {self.imgsz}px)"
        if self.ignored_classes:
            text += f", unknown classes ignored: {','.join(self.ignored_classes)}"
        return text

    def warmup(self) -> None:
        self.detect(np.zeros((480, 640, 3), np.uint8))

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        boxes = self.model.predict(
            np.ascontiguousarray(rgb[..., ::-1]),  # Ultralytics takes arrays as BGR
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.class_ids,
            max_det=100,
            verbose=False,
        )[0].boxes
        found = []
        for box, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True):
            name = self.names[int(cls)]
            name = self.class_map.get(name, name)
            if name is not None:
                found.append(Detection(int(cls), name, conf, tuple(box)))
        return found


class ColorBlobDetector:
    """Stand-in for the fake world, whose shapes YOLO does not know: every blob in the colour of a class is a box."""

    HUE_TOLERANCE = 9  # OpenCV hues, 0 to 179
    MIN_SATURATION = 130
    MIN_VALUE = 45
    MIN_AREA = 30  # [px]
    MAX_AREA_SHARE = 0.3  # of the image

    def __init__(self):
        from .sim.fake_world import OBJECT_CLASSES  # noqa: PLC0415

        self.hues = {}
        for name, spec in OBJECT_CLASSES.items():
            self.hues[name] = int(cv2.cvtColor(np.array([[spec["color"]]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 0])

    def describe(self) -> str:
        return f"colour-blob stand-in ({', '.join(self.hues)})"

    def warmup(self) -> None:
        pass

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        height, width = rgb.shape[:2]
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0].astype(np.int16)
        saturated = (hsv[..., 1] >= self.MIN_SATURATION) & (hsv[..., 2] >= self.MIN_VALUE)
        found = []
        for cls_id, (name, class_hue) in enumerate(self.hues.items()):
            distance = np.abs(hue - class_hue)
            distance = np.minimum(distance, 180 - distance)
            mask = (saturated & (distance <= self.HUE_TOLERANCE)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, _, blobs, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for x, y, w, h, area in blobs[1:].tolist():  # the first one is the background
                if not self.MIN_AREA <= area <= self.MAX_AREA_SHARE * height * width:
                    continue
                conf = 0.55 + 0.4 * min(1.0, area / float(w * h) / 0.8)
                if x == 0 or y == 0 or x + w >= width or y + h >= height:
                    conf *= 0.75  # cut by the border of the image
                box = (float(x), float(y), float(x + w), float(y + h))
                found.append(Detection(cls_id, name, conf, box))
        return found


def detections_from_boxes(boxes: list[dict]) -> list[Detection]:
    """The boxes the simulator sent with a frame, ``[{"class", "box": [x1, y1, x2, y2]}, ...]``, as detections."""
    return [
        Detection(-1, str(b["class"]), float(b.get("conf", 1.0)), tuple(float(v) for v in b["box"]))
        for b in boxes
        if b.get("class") and len(b.get("box", ())) == 4
    ]


def make_detector(kind: str, **settings: Any) -> Detector:
    """The detector named on the command line, "yolo" (with the settings of :class:`YoloDetector`) or "blob"."""
    if kind == "yolo":
        return YoloDetector(**settings)
    if kind == "blob":
        return ColorBlobDetector()
    raise ValueError(f"unknown detector {kind!r} (yolo | blob)")


class DetectorWorker:
    """Runs a detector in a thread. Of every ``key`` (a drone) only the newest frame waits, and the keys take turns, so
    a slow detector skips frames but no drone goes without."""

    def __init__(self, detector: Detector):
        self.detector = detector
        self.n_submitted = self.n_done = self.n_dropped = self.n_failed = 0
        self.avg_ms = 0.0
        self.fps = 0.0
        self.last_error: str | None = None
        self._pending: dict[Hashable, tuple[np.ndarray, Any]] = {}  # in the order of service
        self._results: collections.deque = collections.deque(maxlen=64)
        self._done_times: collections.deque = collections.deque(maxlen=50)
        self._busy = False
        self._stop = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="drone_gcs-detector", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        """A frame is waiting or being looked at."""
        return self._busy or bool(self._pending)

    def submit(self, rgb: np.ndarray, context: Any = None, key: Hashable = 0) -> None:
        """Queue a frame in place of the one that still waits under the same ``key``."""
        with self._cond:
            if key in self._pending:
                self.n_dropped += 1
            self._pending[key] = (rgb, context)  # a replaced key keeps its place in the order
            self.n_submitted += 1
            self._cond.notify_all()

    def poll(self) -> list[tuple[Any, list[Detection], float]]:
        """What was finished since the last call: context, detections and inference time [ms] of every frame."""
        results = []
        while self._results:
            results.append(self._results.popleft())
        return results

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Wait until every submitted frame is ready for :meth:`poll`. False after ``timeout`` seconds."""
        with self._cond:
            return self._cond.wait_for(lambda: not self.busy, timeout)

    def close(self) -> None:
        """Stop the thread. A frame in progress gets two seconds."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(2.0)

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending or self._stop)
                if self._stop:
                    return
                key = next(iter(self._pending))
                rgb, context = self._pending.pop(key)
                self._busy = True
            start = time.perf_counter()
            try:
                detections = self.detector.detect(rgb)
            except Exception as e:  # the ground station goes on, whatever the model does
                self._note_failure(f"{type(e).__name__}: {e}")
            else:
                now = time.perf_counter()
                ms = (now - start) * 1000.0
                self._count(now, ms)
                self._results.append((context, detections, ms))
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def _note_failure(self, error: str) -> None:
        """The frame gets no result. An empty one would mean that nobody is in it."""
        self.n_failed += 1
        if error != self.last_error:  # once, not for every frame
            log.error("the detector failed: %s", error)
        self.last_error = error

    def _count(self, now: float, ms: float) -> None:
        """Update the running mean of the inference time and the rate over the last three seconds."""
        self.avg_ms = ms if self.n_done == 0 else 0.85 * self.avg_ms + 0.15 * ms
        self.n_done += 1
        self._done_times.append(now)
        while now - self._done_times[0] > 3.0:
            self._done_times.popleft()
        span = now - self._done_times[0]
        self.fps = (len(self._done_times) - 1) / span if span > 0 else 0.0
