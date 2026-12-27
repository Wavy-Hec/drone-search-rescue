"""Frames for the videos, with stand-ins for the simulator and the visualizer."""

from __future__ import annotations

import numpy as np
import pytest

from _viewer import FakeWriter, fake_sim, fake_visualizer
from drone_lab import video
from drone_lab.video import VideoRecorder, capture_frame, find_kit_visualizer, playback_speedup


@pytest.mark.parametrize(
    ("rendering", "markers", "calls"),
    [
        (False, True, ["forward", "markers"]),
        (False, False, ["forward"]),
        (True, True, []),  # with a window env.step() has done both
    ],
)
def test_capture_frame_updates_poses_and_markers_without_a_window(rendering, markers, calls):
    sim = fake_sim(rendering)
    frame = capture_frame(sim, fake_visualizer(markers=markers))
    assert sim.calls == calls
    assert frame.shape == (4, 6, 3) and frame.dtype == np.uint8 and frame.flags["C_CONTIGUOUS"]


def test_find_kit_visualizer():
    kit = fake_visualizer("kit")
    assert find_kit_visualizer(fake_sim(visualizers=[fake_visualizer("newton"), kit])) is kit
    assert find_kit_visualizer(fake_sim(visualizers=[fake_visualizer("newton")])) is None
    assert find_kit_visualizer(object()) is None


@pytest.mark.parametrize(("fps", "stride", "speedup"), [(10, 1, 1.0), (30, 1, 3.0), (30, 2, 6.0)])
def test_playback_speed_for_steps_of_a_tenth_of_a_second(fps, stride, speedup):
    assert np.isclose(playback_speedup(fps, 0.1, stride), speedup)


def _recorder(monkeypatch, writer: FakeWriter, pictures) -> VideoRecorder:
    """A recorder whose visualizer shows ``pictures`` one after another: a grey level each, or None."""
    viz = fake_visualizer()
    pictures = iter(pictures)

    def render():
        level = next(pictures)
        return None if level is None else np.full((4, 6, 3), level, dtype=np.uint8)

    viz.render_rgb_array = render
    monkeypatch.setattr(video, "open_mp4_writer", lambda path, fps: writer)
    return VideoRecorder(fake_sim(visualizers=[viz]), "flight.mp4", fps=30, frame_dt=0.1)


def test_the_recorder_leaves_out_empty_frames(monkeypatch, capsys):
    writer = FakeWriter()
    recorder = _recorder(monkeypatch, writer, [None, 0, 5, 6])
    assert [recorder.add_frame() for _ in range(4)] == [False, False, True, True]
    recorder.close()
    recorder.close()
    assert writer.frames == [5, 6] and writer.closed
    out = capsys.readouterr().out
    assert "3x real time" in out and "WARNING" not in out


def test_a_full_disk_ends_the_video_with_a_warning(monkeypatch, capsys):
    writer = FakeWriter(room=2)
    recorder = _recorder(monkeypatch, writer, [1, 2, 3, 4])
    assert [recorder.add_frame() for _ in range(4)] == [True, True, False, False]
    recorder.close()
    assert writer.closed and capsys.readouterr().out.count("No space left on device") == 2  # writing, then closing


def test_without_a_kit_visualizer_there_is_no_video(capsys):
    recorder = VideoRecorder(fake_sim(), "flight.mp4", fps=30, frame_dt=0.1)
    assert recorder.add_frame() is False
    recorder.close()
    assert "no Kit visualizer" in capsys.readouterr().out
