#!/usr/bin/env python3
"""Join the simulator's video and the ground station's dashboard into one demo video, in step.

The two were recorded on their own clocks. Next to every simulator frame comes the newest dashboard frame that is not
ahead of it in sim time. After the last one the dashboard plays on for ``--tail`` seconds.

    python scripts/compose_video.py --gcs runs/sar_live --sim ../sim/runs/sar_live
"""

from __future__ import annotations

import argparse
import csv
import itertools
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def read_times(path: Path, column: str) -> np.ndarray:
    """The sim time of every frame, NaN where the column is empty."""
    with open(path, newline="") as fh:
        return np.array([float(row[column]) if row[column] else np.nan for row in csv.DictReader(fh)])


def match_frames(sim_t: np.ndarray, dash_t: np.ndarray) -> np.ndarray:
    """Index of the dashboard frame for every simulator frame. The first one with data stands in before there is any."""
    known = np.isfinite(dash_t)
    if not known.any():
        raise ValueError("the dashboard recording has no sim times (did the link carry any data?)")
    running = np.maximum.accumulate(np.where(known, dash_t, -np.inf))
    idx = np.searchsorted(running, sim_t, side="right") - 1
    return np.clip(idx, int(np.argmax(known)), len(dash_t) - 1)


class FrameReader:
    """Reads a video forwards. The same frame may be asked for again, an earlier one not."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise OSError(f"cannot read {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.index = -1
        self.frame: np.ndarray | None = None

    def at(self, index: int) -> np.ndarray:
        """The frame ``index``, or the last one of a shorter video."""
        while self.index < index:
            ok, frame = self.cap.read()
            if not ok:
                break
            self.frame, self.index = frame, self.index + 1
        if self.frame is None:
            raise OSError("empty video")
        return self.frame


def compose(sim: np.ndarray, dash: np.ndarray, layout: str) -> np.ndarray:
    """Scale the simulator view to the dashboard's height (side) or width (stack) and join the two."""
    dh, dw = dash.shape[:2]
    sh, sw = sim.shape[:2]
    if layout == "side":
        sim = cv2.resize(sim, (round(sw * dh / sh / 2) * 2, dh), interpolation=cv2.INTER_LANCZOS4)
        return np.hstack([sim, dash])
    sim = cv2.resize(sim, (dw, round(sh * dw / sw / 2) * 2), interpolation=cv2.INTER_LANCZOS4)
    return np.vstack([sim, dash])


def demo_frames(
    sim: FrameReader, dash: FrameReader, sim_t: np.ndarray, dash_t: np.ndarray, layout: str, tail_s: float
) -> Iterator[np.ndarray]:
    """The frames of the demo video, one per simulator frame and then the tail."""
    pick = match_frames(sim_t, dash_t)
    for k, j in enumerate(pick):
        yield compose(sim.at(k), dash.at(int(j)), layout)
    last = sim.at(len(sim_t) - 1)
    for k in range(1, round(tail_s * sim.fps) + 1):
        j = min(int(pick[-1]) + round(k * dash.fps / sim.fps), len(dash_t) - 1)
        yield compose(last, dash.at(j), layout)


def write_video(frames: Iterator[np.ndarray], out: Path, fps: float, crf: int) -> tuple[int, int, int]:
    """Encode the frames as H.264. Returns width, height and number of frames."""
    first = next(frames)
    h, w = first.shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    n = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame in itertools.chain([first], frames):
            encoder.stdin.write(frame.tobytes())
            n += 1
    if encoder.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({encoder.returncode})")
    return w, h, n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gcs", type=Path, required=True, help="ground-station run (dashboard.mp4, dashboard_frames.csv)")
    p.add_argument("--sim", type=Path, required=True, help="simulator run (mission.mp4, mission_frames.csv)")
    p.add_argument("--out", type=Path, default=None, help="output video (default <gcs>/demo.mp4)")
    p.add_argument("--layout", choices=("side", "stack"), default="side")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed; every frame is kept")
    p.add_argument("--tail", type=float, default=4.0, help="dashboard seconds after the last simulator frame")
    p.add_argument("--crf", type=int, default=28, help="H.264 quality: lower is better and larger")
    a = p.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is needed to write the video", file=sys.stderr)
        return 2
    gcs, sim = a.gcs.expanduser(), a.sim.expanduser()
    out = (a.out or gcs / "demo.mp4").expanduser()
    sim_t = read_times(sim / "mission_frames.csv", "t")
    dash_t = read_times(gcs / "dashboard_frames.csv", "sim_t")
    sim_video, dash_video = FrameReader(sim / "mission.mp4"), FrameReader(gcs / "dashboard.mp4")
    fps = sim_video.fps * a.speed
    frames = demo_frames(sim_video, dash_video, sim_t, dash_t, a.layout, a.tail)
    try:
        w, h, n = write_video(frames, out, fps, a.crf)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"wrote {out}: {w} x {h}, {n} frames at {fps:g} fps ({n / fps:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
