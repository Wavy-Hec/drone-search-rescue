"""Mapping flight for ARL-Robot-1 with Isaac Lab's position-tracking policy, used as it was trained.

The task builds on the policy's training task. The policy keeps its 17 inputs, but its position is measured from a
carrot that moves along the survey path instead of from a fixed goal. New are the terrain, a ray caster that maps it,
and terminations for crashes.
"""

from __future__ import annotations

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg
from isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.no_obstacle_env_cfg import (
    NoObstacleEnvCfg,
)
from isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.track_position_state_based_env_cfg import (  # noqa: E501
    ArlTrackPositionStateBasedSceneCfg,
    ObservationsCfg,
    RewardsCfg,
)

from drone_lab.tasks.physics import DronePhysicsCfg
from drone_lab.tasks.survey import mdp as survey_mdp
from drone_lab.terrain import SURVEY_TERRAIN_CFG, terrain_area

COMMAND_NAME = "survey_target"


@configclass
class SurveySceneCfg(ArlTrackPositionStateBasedSceneCfg):
    """Survey terrain, drone (set by the parent config), mapping ray caster and contact sensor."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=SURVEY_TERRAIN_CFG,
        use_terrain_origins=False,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=None,  # shows the generator's colouring by height
        debug_vis=False,
    )

    mapping_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, -0.1)),
        ray_alignment="world",  # like a gimbal: the rays stay vertical when the drone tilts
        pattern_cfg=patterns.GridPatternCfg(resolution=0.25, size=(5.0, 5.0)),  # 21 x 21 rays
        mesh_prim_paths=["/World/ground"],
        max_distance=60.0,
        global_world_only=True,
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=3, debug_vis=False)


@configclass
class SurveyCommandsCfg:
    """The carrot on the survey path."""

    survey_target = survey_mdp.SurveyCarrotCommandCfg(asset_name="robot", debug_vis=True)


@configclass
class SurveyObservationsCfg:
    """The inputs of the training task, with the position measured from the carrot."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Keeps the order of the training task, also for the term it replaces."""

        base_link_position = ObsTerm(
            func=survey_mdp.position_relative_to_target,
            params={"command_name": COMMAND_NAME, "max_offset": 1.0, "per_axis_limit": (1.0, 1.0, 1.0)},
        )

        def __post_init__(self):
            super().__post_init__()
            for term in vars(self).values():
                if isinstance(term, ObsTerm):
                    term.noise = None

    policy: PolicyCfg = PolicyCfg()


@configclass
class SurveyEventCfg:
    """Start at rest at the first waypoint."""

    reset_base = EventTerm(
        func=survey_mdp.reset_root_to_path_start,
        mode="reset",
        params={"command_name": COMMAND_NAME, "position_offset": (0.0, 0.0, 0.0), "yaw": 0.0},
    )


@configclass
class SurveyRewardsCfg(RewardsCfg):
    """The training rewards with the distance measured to the carrot. They are only logged."""

    distance_to_goal_exp = RewTerm(
        func=survey_mdp.target_distance_exp,
        weight=25.0,
        params={"command_name": COMMAND_NAME, "std": 1.5},
    )


@configclass
class SurveyTerminationsCfg:
    """Ends on a crash or 5 s after the end of the path, but not on a time limit."""

    time_out = None
    crash = DoneTerm(func=base_mdp.root_height_below_minimum, params={"minimum_height": -5.0})
    collision = DoneTerm(
        func=base_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*"), "threshold": 1.0},
    )
    flipped = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": 1.75})
    survey_complete = DoneTerm(
        func=survey_mdp.survey_complete, params={"command_name": COMMAND_NAME, "hold_s": 5.0}, time_out=True
    )


def overview_camera(
    area_cfg: TerrainGeneratorCfg = SURVEY_TERRAIN_CFG,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Eye and look-at point of a camera that shows the whole survey area from above and the side."""
    area = terrain_area(area_cfg)
    cx, cy = area.center
    size = max(area.width, area.height)
    return (cx - 0.55 * size, cy - 0.85 * size, 0.7 * size), (cx, cy + 0.05 * size, 0.0)


@configclass
class SurveyEnvCfg(NoObstacleEnvCfg):
    """Survey flight. The parent sets the robot, 100 Hz physics and a 10 Hz policy."""

    scene: SurveySceneCfg = SurveySceneCfg(num_envs=1, env_spacing=2.0)
    observations: SurveyObservationsCfg = SurveyObservationsCfg()
    commands: SurveyCommandsCfg = SurveyCommandsCfg()
    events: SurveyEventCfg = SurveyEventCfg()
    rewards: SurveyRewardsCfg = SurveyRewardsCfg()
    terminations: SurveyTerminationsCfg = SurveyTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 3600.0
        self.sim.physics = DronePhysicsCfg()
        # spawned high above the terrain, then moved to the start of the path by the reset
        self.scene.robot.init_state = replace(self.scene.robot.init_state, pos=(0.0, 0.0, 20.0))
        self.scene.contact_forces.update_period = self.sim.dt
        eye, lookat = overview_camera()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=eye, lookat=lookat)
