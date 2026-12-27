"""Frames for the videos, with stand-ins for the simulator and the visualizer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from drone_lab import video
from drone_lab.video import VideoRecorder, capture_frame, find_kit_visualizer, playback_speedup


def _sim(rendering: bool = False, visualizers=()) -> SimpleNamespace:
    """A simulator that notes in ``calls`` what a capture makes it do."""
    calls: list[str] = []
    return SimpleNamespace(
        calls=calls,
        is_rendering=rendering,
        visualizers=list(visualizers),
        forward=lambda: calls.append("forward"),
        vis_marker_registry=SimpleNamespace(dispatch_callbacks=lambda: calls.append("markers")),
    )


def _visualizer(kind: str = "kit", markers: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        cfg=SimpleNamespace(visualizer_type=kind),
        supports_markers=lambda: markers,
        render_rgb_array=lambda: np.full((4, 6, 4), 7, dtype=np.uint8),
    )


@pytest.mark.parametrize(
    ("rendering", "markers", "calls"),
    [
        (False, True, ["forward", "markers"]),
        (False, False, ["forward"]),
        (True, True, []),  # with a window env.step() has done both
    ],
)
def test_capture_frame_updates_poses_and_markers_without_a_window(rendering, markers, calls):
    sim = _sim(rendering)
    frame = capture_frame(sim, _visualizer(markers=markers))
    assert sim.calls == calls
    assert frame.shape == (4, 6, 3) and frame.dtype == np.uint8 and frame.flags["C_CONTIGUOUS"]


def test_find_kit_visualizer():
    kit = _visualizer("kit")
    assert find_kit_visualizer(_sim(visualizers=[_visualizer("newton"), kit])) is kit
    assert find_kit_visualizer(_sim(visualizers=[_visualizer("newton")])) is None
    assert find_kit_visualizer(object()) is None


@pytest.mark.parametrize(("fps", "stride", "speedup"), [(10, 1, 1.0), (30, 1, 3.0), (30, 2, 6.0)])
def test_playback_speed_for_steps_of_a_tenth_of_a_second(fps, stride, speedup):
    assert np.isclose(playback_speedup(fps, 0.1, stride), speedup)


class _Writer:
    """In place of the MP4 writer. ``frames`` is what the file holds, and the disk has room for ``room`` of them."""

    def __init__(self, room: int = 100):
        self.frames, self.room, self.closed = [], room, False

    def append_data(self, frame):
        self._check_the_disk()
        self.frames.append(int(frame.max()))

    def close(self):
        self.closed = True
        self._check_the_disk()

    def _check_the_disk(self):
        if len(self.frames) == self.room:
            raise OSError(28, "No space left on device")


def _recorder(monkeypatch, writer: _Writer, pictures) -> VideoRecorder:
    """A recorder whose visualizer shows ``pictures`` one after another: a grey level each, or None."""
    viz = _visualizer()
    pictures = iter(pictures)

    def render():
        level = next(pictures)
        return None if level is None else np.full((4, 6, 3), level, dtype=np.uint8)

    viz.render_rgb_array = render
    monkeypatch.setattr(video, "open_mp4_writer", lambda path, fps: writer)
    return VideoRecorder(_sim(visualizers=[viz]), "flight.mp4", fps=30, frame_dt=0.1)


def test_the_recorder_leaves_out_empty_frames(monkeypatch, capsys):
    writer = _Writer()
    recorder = _recorder(monkeypatch, writer, [None, 0, 5, 6])
    assert [recorder.add_frame() for _ in range(4)] == [False, False, True, True]
    recorder.close()
    recorder.close()
    assert writer.frames == [5, 6] and writer.closed
    out = capsys.readouterr().out
    assert "3x real time" in out and "WARNING" not in out


def test_a_full_disk_ends_the_video_with_a_warning(monkeypatch, capsys):
    writer = _Writer(room=2)
    recorder = _recorder(monkeypatch, writer, [1, 2, 3, 4])
    assert [recorder.add_frame() for _ in range(4)] == [True, True, False, False]
    recorder.close()
    assert writer.closed and capsys.readouterr().out.count("No space left on device") == 2  # writing, then closing


def test_without_a_kit_visualizer_there_is_no_video(capsys):
    recorder = VideoRecorder(_sim(), "flight.mp4", fps=30, frame_dt=0.1)
    assert recorder.add_frame() is False
    recorder.close()
    assert "no Kit visualizer" in capsys.readouterr().out
