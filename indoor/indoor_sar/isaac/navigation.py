"""Training task: walk to a goal in a building the robot has never seen, without bumping into anything.

The robot has no map. It sees its laser, its own motion and where the goal is, and decides ten times a second how fast
to walk and turn. The walking policy of ``quadruped/`` turns that into steps and stays as it is. Every episode is one
goal, 2 to 8 m away on foot, on one of 48 random floors. ``isaaclab play`` uses other floors.
"""

from __future__ import annotations

from pathlib import Path

from isaaclab_visualizers.kit import KitVisualizerCfg

import isaaclab.envs.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import CustomQuadRubbleEnvCfg

from . import navigation_terms as terms
from .navigation_terms import COLUMNS, FLOOR_SIZE, RAYS, GoalCommandCfg, SteerActionCfg
from .scene import BUILDING_COLOUR, building_terrain, laser
from .walking import exported_policy, flat_ground

CHECKPOINT = Path(__file__).resolve().parents[3] / "quadruped" / "checkpoints" / "rubble_policy.pt"
PLAY_FLOORS = range(5000, 5048)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        velocity = ObsTerm(func=mdp.base_lin_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1))
        turning = ObsTerm(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1), scale=0.5)
        goal = ObsTerm(func=mdp.generated_commands, params={"command_name": "goal"})
        last_action = ObsTerm(func=mdp.last_action)
        laser = ObsTerm(func=terms.closeness, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    steer: SteerActionCfg | None = None  # set below, from the settings of the walking policy


@configclass
class CommandsCfg:
    goal: GoalCommandCfg = GoalCommandCfg()


@configclass
class EventsCfg:
    friction: EventTerm | None = None  # of the feet; set below, as in the training of the walking policy
    joints = EventTerm(
        func=mdp.reset_joints_by_scale, mode="reset", params={"position_range": (1.0, 1.0), "velocity_range": (0, 0)}
    )
    place = EventTerm(func=terms.place_robot, mode="reset")


@configclass
class RewardsCfg:
    """Weights are per second, and ``reached`` and ``touched`` last one step of 0.1 s: 50 pays 5."""

    progress = RewTerm(func=terms.progress, weight=2.0)
    reached = RewTerm(func=mdp.is_terminated_term, weight=50.0, params={"term_keys": "reached"})
    touched = RewTerm(func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["touched", "flipped"]})
    crowding = RewTerm(func=terms.crowding, weight=-1.0, params={"comfortable": 0.8})
    jerky = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    reached = DoneTerm(func=terms.reached)
    # the trunk, a hip or a thigh met something: a wall, or the ground after a fall
    touched = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["trunk", ".*_hip", ".*_thigh"]),
            "threshold": 1.0,
        },
    )
    flipped = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})


@configclass
class NavigationEnvCfg(ManagerBasedRLEnvCfg):
    """This task on top of the one the walking policy was trained in: the same robot, physics and time step."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode_length_s: float = 25.0

    def __post_init__(self) -> None:
        walking = CustomQuadRubbleEnvCfg()
        self.sim, self.scene = walking.sim, walking.scene
        self.decimation = 5 * walking.decimation  # ten decisions a second; the walking policy makes fifty
        self.sim.render_interval = walking.decimation
        self.scene.num_envs = 1024
        self.scene.terrain.terrain_generator = building_terrain(self.commands.goal.seeds, COLUMNS, FLOOR_SIZE)
        self.scene.terrain.use_terrain_origins = False
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = PreviewSurfaceCfg(diffuse_color=BUILDING_COLOUR)
        self.scene.laser = laser(self.scene.height_scanner.prim_path, directions=10 * RAYS)
        self.scene.height_scanner = None  # the floor is flat, see flat_ground()
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation  # every contact since the last decision
        self.events.friction = walking.events.physics_material
        senses = walking.observations.policy
        senses.enable_corruption = False
        senses.height_scan.func, senses.height_scan.params = flat_ground, {}
        self.actions.steer = SteerActionCfg(
            asset_name="robot",
            policy_path=exported_policy(CHECKPOINT),
            low_level_decimation=walking.decimation,
            low_level_actions=walking.actions.joint_pos,
            low_level_observations=senses,
            debug_vis=False,
        )

    def play_mode(self) -> None:
        """``isaaclab play``: a few robots, on floors that were not trained on."""
        super().play_mode()
        self.sim.default_visualizer_cfg = KitVisualizerCfg(  # look at robot 0
            origin_type="asset", origin_track_path="robot", eye=(-3.0, -3.0, 5.0), lookat=(0.0, 0.0, 0.0)
        )
        self.commands.goal.seeds = tuple(PLAY_FLOORS)
        self.commands.goal.debug_vis = True
        self.scene.terrain.terrain_generator = building_terrain(self.commands.goal.seeds, COLUMNS, FLOOR_SIZE)
