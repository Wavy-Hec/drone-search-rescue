"""The Isaac Sim view as a video, in real time."""

from __future__ import annotations

from isaaclab_visualizers.kit import KitVisualizerCfg


def look_down(cfg, args) -> None:
    """Set up a view from above on a floor of 24 m x 16 m around the origin, for :class:`Film`."""
    window = "kit" in (args.visualizer or [])
    view = {"window_width": 1280, "window_height": 864, "eye": (0.0, -10.0, 21.0), "lookat": (0.0, -0.5, 0.0)}
    cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=not window, **view)]
    args.enable_cameras, args.headless = True, not window


class Film:
    def __init__(self, env, path: str):
        from drone_lab.video import find_kit_visualizer, open_mp4_writer

        self.sim, self.view = env.sim, find_kit_visualizer(env.sim)
        self.writer = open_mp4_writer(path, 25)

    def shoot(self) -> None:
        """Call this 25 times per second of simulated time."""
        from drone_lab.video import capture_frame

        frame = capture_frame(self.sim, self.view) if self.view else None
        if frame is not None and frame.any():
            self.writer.append_data(frame)
