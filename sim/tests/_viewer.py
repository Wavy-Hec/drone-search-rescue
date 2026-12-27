"""Stand-ins for the window of the simulator and for the video file that is recorded from it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def fake_visualizer(kind: str = "kit", markers: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        cfg=SimpleNamespace(visualizer_type=kind),
        supports_markers=lambda: markers,
        render_rgb_array=lambda: np.full((4, 6, 4), 7, dtype=np.uint8),
    )


def fake_sim(rendering: bool = False, visualizers=()) -> SimpleNamespace:
    """A simulator that notes in ``calls`` what a capture makes it do."""
    calls: list[str] = []
    markers = SimpleNamespace(
        dispatch_callbacks=lambda: calls.append("markers"), clear_debug_vis_callback=lambda term: None
    )
    return SimpleNamespace(
        calls=calls,
        is_rendering=rendering,
        visualizers=list(visualizers),
        forward=lambda: calls.append("forward"),
        vis_marker_registry=markers,
    )


class FakeWriter:
    """In place of the MP4 writer. ``frames`` is what the file holds; the disk has room for ``room`` of them."""

    def __init__(self, room: int = 10_000):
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
