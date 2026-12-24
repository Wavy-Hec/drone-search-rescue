"""The mp4 video of the dashboard."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("drone_gcs.video")

MAX_CATCHUP_S = 5.0  # longest stall that is filled with repeated frames


class VideoRecorder:
    """Writes frames in real time: a late one is repeated to fill the gap, a gap over ``MAX_CATCHUP_S`` is cut.

    ``<name>_frames.csv`` next to the video has the simulator time shown in every frame, so that
    ``scripts/compose_video.py`` can line it up with the simulator's own video. With ``transcode`` the mp4v file of
    OpenCV is re-encoded to H.264, which browsers can play.
    """

    def __init__(self, path: Path, fps: float, size: tuple[int, int], transcode: bool = True):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + "_mp4v.mp4")
        self.fps = float(fps)
        self.transcode = transcode
        self.max_catchup = max(1, round(MAX_CATCHUP_S * self.fps))
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter.fourcc(*"mp4v"), self.fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot open a video writer for {self.tmp}")
        self.sim_t: list[str] = []  # simulator time in each frame, "" before the first message
        self.frames = 0
        self.t0: float | None = None
        self.lost_s = 0.0  # time cut out of the video

    @property
    def seconds(self) -> float:
        return self.frames / self.fps

    def write(self, img: np.ndarray, now: float, sim_t: float | None = None) -> None:
        """Write ``img`` for all frames due by ``now`` [s]; ``sim_t`` is the simulator time it shows."""
        if self.t0 is None:
            self.t0 = now
        due = int((now - self.t0 - self.lost_s) * self.fps) + 1
        n = max(1, due - self.frames)
        if n > self.max_catchup:
            gap = (n - self.max_catchup) / self.fps
            self.lost_s += gap
            log.warning("dashboard stalled for %.1f s: %.1f s left out of the video", n / self.fps, gap)
            n = self.max_catchup
        elif n > self.fps:
            log.info("dashboard stalled for %.1f s (video repeats the last frame)", n / self.fps)
        for _ in range(n):
            self.writer.write(img)
        self.sim_t += ["" if sim_t is None else f"{sim_t:.2f}"] * n
        self.frames += n

    def close(self) -> Path | None:
        """Finish the video; returns its path, or None when no frame was written."""
        self.writer.release()
        if self.frames == 0:
            self.tmp.unlink(missing_ok=True)
            return None
        frames_csv = self.path.with_name(self.path.stem + "_frames.csv")
        frames_csv.write_text("frame,sim_t\n" + "".join(f"{k},{t}\n" for k, t in enumerate(self.sim_t)))
        if self.transcode and shutil.which("ffmpeg") and self._to_h264():
            self.tmp.unlink(missing_ok=True)
        else:
            self.tmp.replace(self.path)
        return self.path

    def _to_h264(self) -> bool:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(self.tmp), "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
        ]  # fmt: skip
        try:
            done = subprocess.run(cmd, timeout=900, capture_output=True, text=True)
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("ffmpeg transcode failed: %s", e)
            return False
        if done.returncode != 0 or not self.path.exists():
            log.warning("ffmpeg transcode failed (%s); keeping the mp4v file", done.stderr.strip()[:200])
            return False
        return True
