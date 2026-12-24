"""Frames for the videos, with stand-ins for the simulator and the visualizer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from drone_lab.video import capture_frame, find_kit_visualizer, playback_speedup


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
