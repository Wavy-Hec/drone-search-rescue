"""Training task: walk to a goal in a building the robot has never seen, without bumping into anything.

The robot has no map. It sees its laser, its own motion, and where the goal is, and decides ten times a second how fast
to walk and turn; the walking policy of ``quadruped/`` turns that into steps and stays as it is. In the project the goal
will be the next point on the way the search has planned on the SLAM map, and the policy is there for what is not on
that map. Nothing moves in the training yet.

Every episode is one goal, 2 to 8 m away on foot, on one of 48 random floors. ``isaaclab play`` uses other floors.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import CUBOID_MARKER_CFG
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action_cfg import PreTrainedPolicyActionCfg
from isaaclab_visualizers.kit import KitVisualizerCfg
from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import CustomQuadRubbleEnvCfg

from indoor_sar.goals import plan_goals

from .scene import RESOLUTION, building_terrain, laser, scan
from .walking import exported_policy, flat_ground

if TYPE_CHECKING:  # it loads USD, and Isaac Sim aborts when that happens before it has started
    from isaaclab.envs import ManagerBasedRLEnv

CHECKPOINT = Path(__file__).resolve().parents[3] / "quadruped" / "checkpoints" / "rubble_policy.pt"
FLOOR_SIZE = (12.0, 12.0)  # [m]
FLOORS, COLUMNS = 48, 8
TRAINING_FLOORS, OTHER_FLOORS = range(1000, 1000 + FLOORS), range(5000, 5000 + FLOORS)
REACHED = 0.5  # the robot is there when it is this close to its goal [m]
RAYS = 72  # of the laser, one every 5 degrees
SEES = 4.0  # the policy does not look farther than this [m]


# ------------------------------------------------------------------------------------------------ the goal
class GoalCommand(CommandTerm):
    """Draws a start and a goal for every episode, and knows how far it is still to go."""

    cfg: GoalCommandCfg

    def __init__(self, cfg: GoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        plan = plan_goals(list(cfg.seeds), COLUMNS, FLOOR_SIZE, RESOLUTION, per_floor=cfg.goals_per_floor)
        # the middle of the block of floors is the origin of the world
        middle = torch.tensor([COLUMNS * FLOOR_SIZE[0], -(-len(cfg.seeds) // COLUMNS) * FLOOR_SIZE[1]]) / 2
        self.goals = (torch.tensor(plan.goals) - middle).float().to(self.device)
        self.starts = (torch.tensor(plan.starts) - middle).float().to(self.device)
        self.corners = (torch.tensor(plan.corners) - middle).float().to(self.device)
        self.way = torch.tensor(plan.way).clamp(max=50.0).to(self.device)  # inf in rooms without a way out
        self.goal = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.to_go = torch.zeros(self.num_envs, device=self.device)
        """The shortest way to the goal so far in this episode [m]."""

    def place(self, env_ids: torch.Tensor) -> None:
        """A new goal for these robots, and the robots at rest at one of its starts, facing anywhere."""
        n = len(env_ids)
        goal = torch.randint(len(self.goals), (n,), device=self.device)
        start = self.starts[goal, torch.randint(self.starts.shape[1], (n,), device=self.device)]
        self.goal[env_ids] = goal
        height = self.robot.data.default_root_pose.torch[env_ids, 2:3]
        yaw = (2.0 * torch.rand(n, device=self.device) - 1.0) * torch.pi
        turn = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat([start, height, turn], dim=1), env_ids=env_ids)
        still = torch.zeros(n, 6, device=self.device)
        self.robot.write_root_velocity_to_sim_index(root_velocity=still, env_ids=env_ids)
        self._env.sim.forward()  # or the first scan is still the one from the old place
        self.to_go[env_ids] = self.way_from(start, goal)

    def way_from(self, xy: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Length of the way from places ``(N, 2)`` to goals ``(N,)`` [m], between the cells of the floor plan."""
        ny, nx = self.way.shape[1:]
        u = ((xy - self.corners[goal]) / RESOLUTION - 0.5).clamp(min=0.0)
        x, y = u[:, 0].clamp(max=nx - 1.001), u[:, 1].clamp(max=ny - 1.001)
        ix, iy = x.long(), y.long()
        fx, fy = x - ix, y - iy
        low = (1 - fx) * self.way[goal, iy, ix] + fx * self.way[goal, iy, ix + 1]
        high = (1 - fx) * self.way[goal, iy + 1, ix] + fx * self.way[goal, iy + 1, ix + 1]
        return (1 - fy) * low + fy * high

    def way_now(self) -> torch.Tensor:
        return self.way_from(self.robot.data.root_pos_w.torch[:, :2], self.goal)

    @property
    def command(self) -> torch.Tensor:
        """The goal as the robot sees it: the direction as cosine and sine, and the distance up to ``SEES``, 0 to 1."""
        gap = self.goals[self.goal] - self.robot.data.root_pos_w.torch[:, :2]
        off = torch.atan2(gap[:, 1], gap[:, 0]) - self.robot.data.heading_w.torch
        return torch.stack([off.cos(), off.sin(), gap.norm(dim=1).clamp(max=SEES) / SEES], dim=1)

    def _update_command(self) -> None:
        self.to_go[:] = torch.minimum(self.to_go, self.way_now())

    def _resample_command(self, env_ids) -> None:
        pass  # place() has done it, together with the robot

    def _update_metrics(self) -> None:
        pass  # Isaac Lab logs how the episodes ended by itself: Episode_Termination/reached and the others

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis and not hasattr(self, "marker"):
            marker = replace(CUBOID_MARKER_CFG, prim_path="/Visuals/goal")
            marker.markers["cuboid"].size = (0.3, 0.3, 0.3)
            self.marker = VisualizationMarkers(marker)
        if hasattr(self, "marker"):
            self.marker.set_visibility(debug_vis)

    def _debug_vis_callback(self, event) -> None:
        goals = self.goals[self.goal]
        self.marker.visualize(torch.cat([goals, torch.full_like(goals[:, :1], 0.4)], dim=1))


@configclass
class GoalCommandCfg(CommandTermCfg):
    class_type: type = GoalCommand
    resampling_time_range: tuple[float, float] = (1e9, 1e9)  # one goal per episode
    seeds: tuple[int, ...] = tuple(TRAINING_FLOORS)
    goals_per_floor: int = 16


# ----------------------------------------------------------------------------------------------- the action
class SteerAction(PreTrainedPolicyAction):
    """Speeds for the walking policy, from -1..1 to the range below. Backwards it only creeps: asked for 0.2 m/s, it
    makes about 0.05."""

    cfg: SteerActionCfg

    def __init__(self, cfg: SteerActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        low, high = torch.tensor([cfg.forward, cfg.sideways, cfg.turn], device=self.device).T
        self._middle, self._half = (low + high) / 2, (high - low) / 2

    def actions_for(self, speeds: torch.Tensor) -> torch.Tensor:
        """The actions that ask for these speeds: forward, sideways [m/s], turning [rad/s]."""
        return (speeds - self._middle) / self._half

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = self._middle + self._half * actions.clamp(-1.0, 1.0)


@configclass
class SteerActionCfg(PreTrainedPolicyActionCfg):
    class_type: type = SteerAction
    forward: tuple[float, float] = (-0.2, 0.8)  # [m/s]
    sideways: tuple[float, float] = (-0.25, 0.25)  # [m/s]
    turn: tuple[float, float] = (-1.0, 1.0)  # [rad/s]


# ------------------------------------------------------------------ what it sees, is paid for and must not do
def closeness(env: ManagerBasedRLEnv) -> torch.Tensor:
    """What the policy sees of the laser: 1 at the robot, 0 from ``SEES`` on."""
    return 1.0 - scan(env, RAYS).clamp(max=SEES) / SEES


def progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How fast the robot gets closer to the goal than it has been before [m/s]. Walking to and fro pays nothing."""
    goal = env.command_manager.get_term("goal")
    return (goal.to_go - goal.way_now()).clamp(min=0.0) / env.step_dt


def crowding(env: ManagerBasedRLEnv, comfortable: float) -> torch.Tensor:
    """0 when nothing is closer than ``comfortable`` [m], rising to 1."""
    return (1.0 - scan(env, RAYS).amin(dim=1) / comfortable).clamp(min=0.0)


def reached(env: ManagerBasedRLEnv) -> torch.Tensor:
    goal = env.command_manager.get_term("goal")
    return (goal.goals[goal.goal] - goal.robot.data.root_pos_w.torch[:, :2]).norm(dim=1) < REACHED


def place_robot(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice) -> None:
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    env.command_manager.get_term("goal").place(env_ids)


def shortest_way(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Actions of a robot that knows the floor plan: it turns towards the neighbouring place from which the way to the
    goal is shortest, and walks there. The yardstick for a trained policy, which only has its laser."""
    goal, robot = env.command_manager.get_term("goal"), env.scene["robot"]
    around = torch.arange(16, device=env.device) * torch.pi / 8
    places = robot.data.root_pos_w.torch[:, None, :2] + 0.5 * torch.stack([around.cos(), around.sin()], dim=1)
    ways = torch.stack([goal.way_from(places[:, k], goal.goal) for k in range(16)], dim=1)
    off = torch.remainder(around[ways.argmin(dim=1)] - robot.data.heading_w.torch + torch.pi, 2 * torch.pi) - torch.pi
    speeds = torch.stack([0.6 * off.cos().clamp(min=0.0) ** 2, torch.zeros_like(off), 1.5 * off], dim=1)
    return env.action_manager.get_term("steer").actions_for(speeds)


# ------------------------------------------------------------------------------------------------- the task
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        velocity = ObsTerm(func=mdp.base_lin_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1))
        turning = ObsTerm(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1), scale=0.5)
        goal = ObsTerm(func=mdp.generated_commands, params={"command_name": "goal"})
        last_action = ObsTerm(func=mdp.last_action)
        laser = ObsTerm(func=closeness, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class CommandsCfg:
    goal: GoalCommandCfg = GoalCommandCfg()


@configclass
class EventsCfg:
    friction: EventTerm | None = None  # of the feet, as in the training of the walking policy
    joints = EventTerm(
        func=mdp.reset_joints_by_scale, mode="reset", params={"position_range": (1.0, 1.0), "velocity_range": (0, 0)}
    )
    place = EventTerm(func=place_robot, mode="reset")


@configclass
class RewardsCfg:
    """Weights are per second; ``reached`` and ``touched`` last one step of 0.1 s."""

    progress = RewTerm(func=progress, weight=2.0)
    reached = RewTerm(func=mdp.is_terminated_term, weight=50.0, params={"term_keys": "reached"})
    touched = RewTerm(func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["touched", "flipped"]})
    crowding = RewTerm(func=crowding, weight=-1.0, params={"comfortable": 0.8})
    jerky = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    reached = DoneTerm(func=reached)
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
        self.scene.terrain.visual_material = PreviewSurfaceCfg(diffuse_color=(0.62, 0.6, 0.56))
        self.scene.laser = laser(self.scene.height_scanner.prim_path, directions=10 * RAYS)
        self.scene.height_scanner = None  # the floor is flat, see flat_ground()
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation  # every contact since the last decision
        self.events.friction = walking.events.physics_material
        senses = walking.observations.policy
        senses.enable_corruption = False
        senses.height_scan.func, senses.height_scan.params = flat_ground, {}
        self.actions = SteerActionsCfg()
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
        self.commands.goal.seeds = tuple(OTHER_FLOORS)
        self.commands.goal.debug_vis = True
        self.scene.terrain.terrain_generator = building_terrain(self.commands.goal.seeds, COLUMNS, FLOOR_SIZE)


@configclass
class SteerActionsCfg:
    steer: SteerActionCfg | None = None
