"""The ground station: takes the messages of the link or a recording, maps, detects, shows the dashboard, reports."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .dashboard import LAYERS, Dashboard
from .detector import DetectorWorker, detections_from_boxes, make_detector
from .link import Receiver
from .noise import NoiseCfg, NoiseInjector
from .protocol import CAMERA, MISSION, Message, ProtocolError
from .replay import ReplaySource
from .report import format_summary, write_report
from .state import GCSConfig, GCSState
from .video import VideoRecorder

log = logging.getLogger("drone_gcs.app")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class AppConfig:
    addr: str | None = None  # link address, None = the default socket
    name: str | None = None  # run folder in out_dir, None = a time stamp
    out_dir: Path = PROJECT_ROOT / "runs"
    headless: bool = False
    fps: float = 12.0  # dashboard and video
    size: tuple[int, int] = (1600, 900)  # [px]
    detector: str = "yolo"  # yolo | blob | gt | none
    weights: str | None = None
    device: str = "cpu"  # the GPU belongs to the simulator
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    classes: str | None = None
    class_map: str | None = None
    layer: str = "elevation"
    show_gt: bool = False
    exit_on_end: bool | None = None  # None: only without a window
    linger: float = 2.0  # time to go on after END [s]
    max_time: float | None = None  # [s]
    video: bool = True
    transcode: bool = True
    screenshot_at: list[float] = field(default_factory=list)  # [s]
    auto_layer_cycle: float | None = None  # switch the map layer this often [s]
    window_pos: tuple[int, int] | None = None
    record: str | None = None  # save the link stream here, "" = link.dgcrec in the run folder
    replay: Path | None = None  # recording to process instead of the link
    replay_speed: float = 0.0  # 0 = as fast as possible without skipping a frame, 1 = real time
    noise: NoiseCfg | None = None  # added to the messages as they arrive
    gcs: GCSConfig = field(default_factory=GCSConfig)


def decode_key(key: int) -> str | None:
    """Character of a ``cv2.waitKeyEx`` code, ``"esc"``, or None for any other key.

    With Qt the arrow keys arrive as X keysyms (Left = 0xFF51, its low byte is "Q"). GTK puts the modifiers in the bits
    from 16 on. So the low 16 bits count, and only if they are Latin-1.
    """
    if key < 0:
        return None
    k = key & 0xFFFF
    if k == 27:
        return "esc"
    if k < 32 or k > 0xFF:
        return None
    return chr(k).lower()


def link_label(address: str) -> str:
    """Address for the screen, without the folder of a socket."""
    if address.startswith("unix:"):
        return "unix:" + Path(address[5:]).name
    return address


def resolve_run_dir(out_dir: Path, name: str | None) -> Path:
    """Create the run folder, with ``_2``, ``_3``, ... behind the name if it is taken."""
    base = Path(out_dir).expanduser()
    name = name or f"{datetime.now():%Y%m%d_%H%M%S}_gcs"
    run_dir = base / name
    k = 2
    while run_dir.exists() and any(run_dir.iterdir()):
        run_dir = base / f"{name}_{k}"
        k += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class GCSApp:
    def __init__(self, cfg: AppConfig):
        if cfg.record is not None and cfg.replay is not None:
            raise ValueError("record and replay cannot be combined (the replayed file is the recording)")
        self.cfg = cfg
        self.run_dir = resolve_run_dir(cfg.out_dir, cfg.name)
        self.state = GCSState(cfg.gcs)
        self.gen = 0  # number of the mission: detections of an archived one are dropped
        self.reports: list[Path] = []  # folders of the archived missions

        self.record_path: Path | None = None
        if cfg.record is not None:
            self.record_path = Path(cfg.record) if cfg.record else self.run_dir / "link.dgcrec"
        self.replay = ReplaySource(cfg.replay, cfg.replay_speed) if cfg.replay is not None else None
        self.receiver = self.replay if self.replay is not None else Receiver(cfg.addr, record=self.record_path)
        self.lossless = self.replay is not None and cfg.replay_speed <= 0  # replay without skipping a frame
        self.noise = NoiseInjector(cfg.noise) if cfg.noise is not None else None

        self.worker: DetectorWorker | None = None
        self.detector_desc = "detector off"
        self.dashboard = Dashboard(cfg.size)
        self.window: str | None = None
        self.recorder: VideoRecorder | None = None
        self.ui = {
            "layer": cfg.layer,
            "stat": "mean",
            "show_gt": cfg.show_gt,
            "active_drone": None,
            "detector_on": False,
        }
        self.shots = 0
        self.loop_ms = 0.0
        self.t_start = time.monotonic()
        self.quit_reason: str | None = None

    def _init_detector(self) -> None:
        c = self.cfg
        if c.detector == "none":
            return
        if c.detector == "gt":
            self.detector_desc = "ground-truth boxes from the simulator"
            self.ui["detector_on"] = True
            log.info(
                "detector: %s (needs a simulator that sends them, e.g. sar_mission.py --gt_boxes)", self.detector_desc
            )
            return
        options = {}
        if c.detector == "yolo":
            names = ("weights", "device", "conf", "iou", "imgsz", "classes", "class_map")
            options = {name: getattr(c, name) for name in names}
        detector = make_detector(c.detector, **options)
        detector.warmup()
        self.worker = DetectorWorker(detector)
        self.detector_desc = detector.describe()
        self.ui["detector_on"] = True
        log.info("detector: %s", self.detector_desc)

    @property
    def exit_on_end(self) -> bool:
        """Whether to stop after the landing. Without a window nobody could close the station."""
        return self.window is None if self.cfg.exit_on_end is None else self.cfg.exit_on_end

    def _init_window(self) -> None:
        if self.cfg.headless:
            return
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            log.warning("no DISPLAY: running headless (recording only)")
            return
        title = f"drone_gcs - {self.run_dir.name}"
        try:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
            if self.cfg.window_pos:
                cv2.moveWindow(title, *self.cfg.window_pos)
            self.window = title
        except cv2.error as e:
            log.warning("cannot open a window (%s): running headless", e)

    def _init_video(self) -> None:
        if not self.cfg.video:
            return
        try:
            self.recorder = VideoRecorder(
                self.run_dir / "dashboard.mp4", self.cfg.fps, self.cfg.size, self.cfg.transcode
            )
        except RuntimeError as e:
            log.error("%s", e)

    def _install_signals(self) -> None:
        def handler(signum, _frame):
            self.quit_reason = f"signal {signal.Signals(signum).name}"

        for s in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError):  # not in the main thread
                signal.signal(s, handler)

    def _start_link(self) -> bool:
        try:
            self.receiver.start()
        except (OSError, RuntimeError, ProtocolError) as e:
            if self.replay is not None:
                log.error("cannot replay %s: %s", self.replay.path, e)
            else:
                log.error("cannot listen on %s: %s", self.receiver.address_str, e)
            return False
        if self.replay is not None:
            pace = "as fast as possible, no frame skipped" if self.lossless else f"{self.replay.speed:g}x real time"
            log.info("replaying %s, %s  (run dir %s)", self.replay.path, pace, self.run_dir)
        else:
            log.info("listening on %s  (run dir %s)", self.receiver.address_str, self.run_dir)
        if self.record_path is not None:
            log.info("recording the link to %s", self.record_path)
        if self.noise is not None:
            self.state.event(f"sensor noise on the incoming messages: {self.cfg.noise.spec() or 'all levels 0'}")
        return True

    def ui_dict(self) -> dict:
        """What the dashboard shows besides the mission state."""
        rate, byte_rate = self.receiver.rates()
        w = self.worker
        return {
            **self.ui,
            "link": {
                "connected": self.receiver.connected,
                "msg_rate": rate,
                "byte_rate": byte_rate,
                "bytes": self.receiver.total_bytes,
                "label": link_label(self.receiver.address_str),
                "dropped": int(sum(self.receiver.dropped.values())),
            },
            "detector": {
                "on": w is not None or self.cfg.detector == "gt",
                "name": self.detector_desc,
                "kind": self.cfg.detector,
                "ms": w.avg_ms if w else 0.0,
                "fps": w.fps if w else 0.0,
                "failed": w.n_failed if w else 0,
            },
            "recording": self.recorder is not None,
            "rec_seconds": self.recorder.seconds if self.recorder else 0.0,
        }

    def screenshot(self, canvas: np.ndarray, tag: str) -> None:
        folder = self.run_dir / "screenshots"
        folder.mkdir(exist_ok=True)
        self.shots += 1
        path = folder / f"{tag}_{self.shots:02d}_T{self.state.mission_time:06.1f}s.png"
        cv2.imwrite(str(path), canvas)
        self.state.event(f"screenshot saved: {path.name}")

    def _next_layer(self) -> None:
        self.ui["layer"] = LAYERS[(LAYERS.index(self.ui["layer"]) + 1) % len(LAYERS)]

    def handle_key(self, key: int, canvas: np.ndarray) -> None:
        """Act on a ``cv2.waitKeyEx`` code."""
        k = decode_key(key)
        if k in ("q", "esc"):
            self.quit_reason = f"user ({k})"
        elif k == "m":
            self._next_layer()
        elif k == "e":
            self.ui["stat"] = "max" if self.ui["stat"] == "mean" else "mean"
        elif k == "g":
            self.ui["show_gt"] = not self.ui["show_gt"]
        elif k == "c" and self.state.drones:
            ids = sorted(self.state.drones)
            current = self.ui["active_drone"]
            self.ui["active_drone"] = ids[(ids.index(current) + 1) % len(ids)] if current in ids else ids[0]
        elif k == "s":
            self.screenshot(canvas, "shot")

    def _apply_detector_results(self) -> None:
        if self.worker is None:
            return
        for (gen, frame), detections, ms in self.worker.poll():
            if gen == self.gen and frame.drone_id in self.state.drones:
                self.state.apply_detections(frame, detections, ms)

    def handle_message(self, msg: Message) -> None:
        """Apply a message to the mission state and give a camera frame to the detector."""
        if self.noise is not None:
            msg = self.noise.apply(msg)
        if msg.type == MISSION and self.state.mission is not None and self.state.has_data:
            same_mission = msg.fields.get("mission_id") == self.state.mission.get("mission_id")
            if not same_mission:
                self._rollover()
        frame = self.state.apply(msg)
        if frame is None:
            return
        if self.worker is not None:
            self.worker.submit(frame.rgb, (self.gen, frame), key=frame.drone_id)
        elif self.cfg.detector == "gt" and frame.gt_boxes is not None:
            self.state.apply_detections(frame, detections_from_boxes(frame.gt_boxes), 0.0)

    def _replay_until(self, deadline: float) -> None:
        """Lossless replay: apply messages until ``deadline`` (``time.monotonic()``), at least one.

        The detections of a camera frame are applied before the next message is read. So no frame is skipped, and the
        result does not depend on the speed of the computer.
        """
        while self.quit_reason is None:
            msg = self.replay.next_message()
            if msg is None:
                return
            self.handle_message(msg)
            if msg.type == CAMERA and self.worker is not None:
                self.worker.wait_idle()
                self._apply_detector_results()
            if time.monotonic() >= deadline:
                return

    def _rollover(self) -> None:
        """Another mission starts: report the current one into a subfolder and begin with an empty state."""
        self._apply_detector_results()  # what is finished still belongs to the old mission
        old = self.state
        folder = self.run_dir / f"mission{old.missions_seen}_{old.mission.get('name', 'survey')}"
        try:
            write_report(old, folder, warning=self._detector_warning())
            self.reports.append(folder)
            log.info("new mission: previous one archived in %s", folder)
        except Exception:  # noqa: BLE001  (the new mission goes on)
            log.exception("could not archive the previous mission")
        self.state = GCSState(self.cfg.gcs)
        self.state.missions_seen = old.missions_seen
        # The ground truth holds until the simulator sends another one, and the senders are still connected.
        self.state.gt_objects = old.gt_objects
        self.state.gt_terrain = old.gt_terrain
        self.state.senders = dict(old.senders)
        self.gen += 1
        self.ui["active_drone"] = None

    def run(self) -> int:
        """Run until the END, a key, a signal or the time limit, then write the report; returns the exit code."""
        self._install_signals()
        if not self._start_link():
            return 2
        try:
            self._init_detector()
        except Exception as e:  # noqa: BLE001  (the station can map without a detector)
            log.error("detector disabled: %s", e)
            self.detector_desc = f"detector failed: {e}"[:80]
        self._init_window()
        self._init_video()
        try:
            self._loop()
        finally:
            self.finish()
        return 0

    def _loop(self) -> None:
        shots_due = sorted(self.cfg.screenshot_at)
        period = 1.0 / max(1.0, self.cfg.fps)
        next_tick = last_cycle = time.monotonic()
        while self.quit_reason is None:
            t0 = time.monotonic()
            if self.lossless:
                self._replay_until(next_tick)
            else:
                for msg in self.receiver.drain():
                    self.handle_message(msg)
            self._apply_detector_results()
            if self.ui["active_drone"] is None and self.state.drones:
                self.ui["active_drone"] = min(self.state.drones)

            canvas = self.dashboard.render(self.state, self.ui_dict())
            now = time.monotonic()
            elapsed = now - self.t_start
            if self.window is not None:
                self._show(canvas)
            if self.recorder is not None:
                self.recorder.write(canvas, now, self.state.t_now)
            while shots_due and elapsed >= shots_due[0]:
                shots_due.pop(0)
                self.screenshot(canvas, "auto")
            if self.cfg.auto_layer_cycle and now - last_cycle >= self.cfg.auto_layer_cycle:
                last_cycle = now
                self._next_layer()

            reason = self._stop_reason(elapsed)
            if reason is not None:
                self.quit_reason = reason
            self.loop_ms = 0.9 * self.loop_ms + 0.1 * (time.monotonic() - t0) * 1000
            next_tick += period
            wait = next_tick - time.monotonic()
            if wait <= 0:
                next_tick = time.monotonic()
            elif not self.lossless or self.replay.finished:  # a lossless replay uses the time for the next messages
                time.sleep(wait)

    def _show(self, canvas: np.ndarray) -> None:
        cv2.imshow(self.window, canvas)
        self.handle_key(cv2.waitKeyEx(1), canvas)
        try:
            closed = cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            closed = True
        if closed:
            self.quit_reason = "window closed"

    def _stop_reason(self, elapsed: float) -> str | None:
        """Why the station should stop by itself now, or None."""
        if self.cfg.max_time is not None and elapsed >= self.cfg.max_time:
            return "max time"
        if not self.exit_on_end:
            return None
        if not self.state.ended:  # a recording can stop before the END of its mission
            return "end of recording" if self.replay is not None and self.replay.finished else None
        # A lossless replay is read to its end. Whether a later mission in it counts must not depend on the speed.
        if self.lossless and not self.replay.finished:
            return None
        if time.time() - self.state.end_wall < self.cfg.linger:
            return None
        return f"mission end ({self.state.end_reason})"

    def finish(self) -> None:
        """Stop everything, then write the report. An error there, such as a full disk, ends the program."""
        log.info("stopping: %s", self.quit_reason)
        if self.worker is not None:
            self._apply_detector_results()  # results that finished in the meantime still count
            self.worker.close()
        self.receiver.close()
        if self.replay is None and self.receiver.recorder is not None:
            rec = self.receiver.recorder
            log.info(
                "link recorded: %d frames, %.1f MB before compression, in %s", rec.frames, rec.nbytes / 1e6, rec.path
            )
        if self.window is not None:
            with contextlib.suppress(cv2.error):  # already closed by the user
                cv2.destroyWindow(self.window)
                for _ in range(5):
                    cv2.waitKey(1)
        video = self.recorder.close() if self.recorder is not None else None
        warning = self._detector_warning()
        extra = {"gcs": self._station_summary()}
        summary = write_report(self.state, self.run_dir, video_path=video, extra=extra, warning=warning)
        print(format_summary(summary))
        if warning is not None:
            print(f"  WARNING: {warning}")
        print(f"report: {self.run_dir}")

    def _detector_warning(self) -> str | None:
        """Why "0 found" may not mean that nobody is there, else None."""
        if not self.ui["detector_on"]:
            return f"no detector ran ({self.detector_desc})"
        w = self.worker
        if w is None or w.n_failed == 0:
            return None
        return f"the detector failed on {w.n_failed} of {w.n_failed + w.n_done} images ({w.last_error})"

    def _station_summary(self) -> dict:
        """The ``gcs`` part of ``summary.json``."""
        worker, replay = self.worker, self.replay
        return {
            "quit_reason": self.quit_reason,
            "detector": self.detector_desc,
            "detector_mean_ms": round(worker.avg_ms, 2) if worker else None,
            "detector_frames": worker.n_done if worker else 0,
            "detector_dropped_frames": worker.n_dropped if worker else 0,
            "detector_failed_frames": worker.n_failed if worker else 0,
            "detector_error": worker.last_error if worker else None,
            "dashboard_loop_ms": round(self.loop_ms, 2),
            "link_bytes": self.receiver.total_bytes,
            "link_messages": dict(self.receiver.counts),
            "link_dropped": self.receiver.dropped,
            "link_errors": self.receiver.errors[-5:],
            "recording": self.record_path.name if self.record_path is not None else None,
            "replay": {"file": replay.path.name, "speed": replay.speed} if replay is not None else None,
            "noise": self.cfg.noise.to_dict() if self.cfg.noise is not None else None,
            "screenshots": self.shots,
            "archived_missions": [p.name for p in self.reports],
        }
