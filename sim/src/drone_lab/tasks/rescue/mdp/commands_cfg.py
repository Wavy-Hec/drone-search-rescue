"""Settings of the path-following velocity command."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

ROUTE_MARKER_CFG = VisualizationMarkersCfg(  # orange
    prim_path="/Visuals/Rescue/route",
    markers={
        "route": sim_utils.SphereCfg(
            radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.41, 0.2))
        )
    },
)

TARGET_MARKER_CFG = VisualizationMarkersCfg(  # blue
    prim_path="/Visuals/Rescue/target",
    markers={
        "target": sim_utils.SphereCfg(
            radius=0.07, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.47, 0.84))
        )
    },
)

GOAL_MARKER_CFG = VisualizationMarkersCfg(  # flat green disc
    prim_path="/Visuals/Rescue/goal",
    markers={
        "goal": sim_utils.CylinderCfg(
            radius=0.35,
            height=0.04,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.11, 0.69, 0.48)),
        )
    },
)


@configclass
class PathFollowCommandCfg(CommandTermCfg):
    """Velocity command that makes the robot follow a route.

    The route is ``path_xy``, or read from ``path_file``, or else planned at start-up from ``start_xy`` to ``goal_xy``.
    """

    class_type: type | str = "drone_lab.tasks.rescue.mdp.commands:PathFollowCommand"

    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # [s], i.e. only when the environment resets
    ranges: UniformVelocityCommandCfg.Ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
    )  # what the walking policy was trained for; every command is clipped to it

    # route
    path_xy: list[list[float]] | None = None  # points every 0.1 m or so [m, world]
    path_z: list[float] | None = None  # terrain height under them [m] (None: read from the stage)
    path_file: str | None = None  # JSON with path_xy, such as the plan.json of rescue_finale.py
    final_leg_m: float = 0.0  # straight piece at the end [m]; from lookahead_m up, the robot stops at a line across it
    start_xy: tuple[float, float] = MISSING  # [m]
    goal_xy: tuple[float, float] = MISSING  # the person [m]
    person_xy: tuple[float, float] | None = None  # [m] (None: goal_xy, the file's person or the end of the route)
    plan_resolution: float = 0.25  # cell size of the start-up plan [m]
    terrain_prim_path: str = "/World/ground"

    # path follower
    cruise_speed: float = 0.7  # [m/s]
    min_speed: float = 0.3  # [m/s]; for much smaller commands the policy stands still
    lookahead_m: float = 0.8
    lateral_gain: float = 0.6  # sideways speed per metre beside the route [1/s]
    max_lateral_speed: float = 0.25  # [m/s]
    max_yaw_rate: float = 0.9  # it slows down in tighter bends than this allows [rad/s]
    goal_tolerance_m: float = 0.35  # it stops this close to the end of a route without a final leg

    # after a fall
    respawn_on_fall: bool = True  # on the route near the fall, not at the start
    respawn_backoff_m: float = 0.5  # this far back along the route
    spawn_height_offset: float = 0.08  # above the standing height [m]

    # display
    marker_spacing: float = 0.5  # between the route markers [m]
    route_visualizer_cfg: VisualizationMarkersCfg = ROUTE_MARKER_CFG
    target_visualizer_cfg: VisualizationMarkersCfg = TARGET_MARKER_CFG
    goal_visualizer_cfg: VisualizationMarkersCfg = GOAL_MARKER_CFG
