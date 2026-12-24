"""Settings of the moving reference."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

REFERENCE_MARKER_CFG = VisualizationMarkersCfg(  # red: now, orange: ahead
    prim_path="/Visuals/TrackTrajectory/reference",
    markers={
        "now": sim_utils.SphereCfg(
            radius=0.08, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.1))
        ),
        "ahead": sim_utils.SphereCfg(
            radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.6, 0.1))
        ),
    },
)


@configclass
class TrajectoryReferenceCommandCfg(CommandTermCfg):
    """A new random trajectory around the env origin at every reset."""

    class_type: type | str = "drone_lab.tasks.track_trajectory.mdp.commands:TrajectoryReferenceCommand"

    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # [s], i.e. only when the environment resets

    shape_weights: dict[str, float] = {"circle": 1.0, "figure8": 1.0, "lissajous": 1.0, "random": 1.0}
    size_range: tuple[float, float] = (0.8, 2.5)  # radius or half-width [m]
    speed_range: tuple[float, float] = (0.3, 1.5)  # peak speed [m/s]
    z_offset_range: tuple[float, float] = (-0.5, 0.5)  # height above the env origin [m]
    z_amp_range: tuple[float, float] = (0.0, 0.5)  # of the vertical wave [m]
    lookahead_times: tuple[float, ...] = (0.5, 1.0)  # [s]

    # set values instead of random ones, for evaluation
    fixed_shape: str | None = None
    fixed_size: float | None = None
    fixed_speed: float | None = None
    fixed_z_amp: float | None = None

    reference_visualizer_cfg: VisualizationMarkersCfg = REFERENCE_MARKER_CFG
