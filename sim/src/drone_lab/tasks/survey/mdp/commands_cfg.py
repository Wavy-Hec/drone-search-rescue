"""Settings of the survey carrot."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

CARROT_MARKER_CFG = VisualizationMarkersCfg(  # red
    prim_path="/Visuals/Survey/carrot",
    markers={
        "carrot": sim_utils.SphereCfg(
            radius=0.18, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.1))
        )
    },
)

PATH_MARKER_CFG = VisualizationMarkersCfg(  # cyan
    prim_path="/Visuals/Survey/path",
    markers={
        "path": sim_utils.SphereCfg(
            radius=0.08, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.75, 1.0))
        )
    },
)


@configclass
class SurveyCarrotCommandCfg(CommandTermCfg):
    """A target that slides along a survey path. The path is planned once, over the terrain of the scene."""

    class_type: type | str = "drone_lab.tasks.survey.mdp.commands:SurveyCarrotCommand"

    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # [s], i.e. only when the environment resets

    # path
    pattern: str = "lawnmower"  # or "spiral", "figure8", "waypoints"
    spacing: float = 4.0  # between lines or rings [m], less than the 5 m the ray caster covers
    altitude: float = 4.0  # above the highest terrain point of the area [m]
    area: tuple[float, float, float, float] | None = None  # x_min, x_max, y_min, y_max [m] (None: the whole terrain)
    area_margin: float = 0.0  # distance to the edge of the area [m]
    direction: str = "x"  # of the lawnmower lines, or "y"
    turn: str = "round"  # U-turns outside the area, or "square"
    figure8_loops: int = 1
    waypoints: list[list[float]] | None = None  # for "waypoints": [x, y] at the survey altitude, or [x, y, z] [m]
    multi_env_mode: str = "split"  # several drones share the area, or "copy": all fly the same path
    path_resolution: float = 0.25  # between the points of the path [m]
    terrain_prim_path: str = "/World/ground"

    # carrot
    speed: float = 1.0  # [m/s]
    max_accel: float | None = None  # [m/s^2] (None: at full speed at once); waiting for the drone may brake harder
    max_lead: float = 1.0  # it stops this far from the drone [m]: the policy was trained within 1 m of its goal
    slow_lead: float = 0.7  # it slows down from this distance on [m]
    lookahead_times: tuple[float, ...] = (0.5, 1.0)  # [s], for a trajectory-tracking policy

    # display
    marker_spacing: float = 1.0  # between the path markers [m]
    carrot_visualizer_cfg: VisualizationMarkersCfg = CARROT_MARKER_CFG
    path_visualizer_cfg: VisualizationMarkersCfg = PATH_MARKER_CFG
