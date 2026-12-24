"""MP4 recording of what a Kit visualizer shows, also without a window. Imports without a simulator."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from imageio.core.format import Format

    from isaaclab.sim import SimulationContext
    from isaaclab.visualizers.base_visualizer import BaseVisualizer


def find_kit_visualizer(sim: SimulationContext) -> BaseVisualizer | None:
    """The first Kit visualizer that can render frames, or None."""
    for viz in getattr(sim, "visualizers", []) or []:
        if getattr(viz.cfg, "visualizer_type", None) == "kit" and hasattr(viz, "render_rgb_array"):
            return viz
    return None


def capture_frame(sim: SimulationContext, viz: BaseVisualizer) -> np.ndarray | None:
    """One RGB frame (H, W, 3) uint8 with the current poses and markers, or None if nothing was rendered."""
    if not sim.is_rendering:
        # env.step() neither syncs the stage nor moves the markers for a visualizer without a window
        # (Isaac Lab's own recorder does the same: isaaclab/envs/utils/video_recorder.py)
        sim.forward()
        if viz.supports_markers():
            sim.vis_marker_registry.dispatch_callbacks()
    frame = viz.render_rgb_array()
    return None if frame is None else np.ascontiguousarray(frame[:, :, :3])


def open_mp4_writer(path: str | Path, fps: float) -> Format.Writer:
    import imageio.v2 as imageio

    # the default macro block size of 16 would rescale 1280 x 720 frames
    return imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=8)


def playback_speedup(fps: float, step_dt: float, stride: int = 1) -> float:
    """How many times faster than real time a video plays that has one frame per ``stride`` steps of ``step_dt`` s."""
    return float(fps) * float(step_dt) * max(1, int(stride))
