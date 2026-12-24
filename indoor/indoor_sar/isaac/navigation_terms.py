"""The parts of the navigation task: the goal, the action, and what the robot sees, is paid for and must not do."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import CUBOID_MARKER_CFG
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action_cfg import PreTrainedPolicyActionCfg

from indoor_sar.goals import plan_goals

from .scene import RESOLUTION, scan

if TYPE_CHECKING:  # it loads USD, and Isaac Sim aborts when that happens before it has started
    from isaaclab.envs import ManagerBasedRLEnv

FLOOR_SIZE = (12.0, 12.0)  # [m]
COLUMNS = 8  # floors side by side
TRAINING_FLOORS = range(1000, 1048)
REACHED = 0.5  # the robot is there when it is this close to its goal [m]
RAYS = 72  # of the laser, one every 5 degrees
SIGHT = 4.0  # the policy does not look farther than this [m]


class GoalCommand(CommandTerm):
    """Draws a start and a goal for every episode, and knows how far it is still to go."""

    cfg: GoalCommandCfg

    def __init__(self, cfg: GoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        plan = plan_goals(list(cfg.seeds), COLUMNS, FLOOR_SIZE, RESOLUTION)
        # the middle of the block of floors is the origin of the world
        middle = torch.tensor([COLUMNS * FLOOR_SIZE[0], math.ceil(len(cfg.seeds) / COLUMNS) * FLOOR_SIZE[1]]) / 2
        self.goals = (torch.tensor(plan.goals) - middle).float().to(self.device)
        self.starts = (torch.tensor(plan.starts) - middle).float().to(self.device)
        self.corners = (torch.tensor(plan.corners) - middle).float().to(self.device)
        self.way = torch.tensor(plan.way).clamp(max=50.0).to(self.device)  # inf in rooms without a way out
        self.goal = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.to_go = torch.zeros(self.num_envs, device=self.device)  # the shortest it has been in this episode [m]

    def place(self, env_ids: torch.Tensor) -> None:
        """Give these robots a new goal, and put them at one of its starts, at rest and facing anywhere."""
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
        """Length of the way from places ``(N, 2)`` to goals ``(N,)`` [m], interpolated between the cells."""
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
        """The goal as the robot sees it: the direction as cosine and sine, and the distance up to ``SIGHT``, 0 to 1."""
        gap = self.goals[self.goal] - self.robot.data.root_pos_w.torch[:, :2]
        off = torch.atan2(gap[:, 1], gap[:, 0]) - self.robot.data.heading_w.torch
        return torch.stack([off.cos(), off.sin(), gap.norm(dim=1).clamp(max=SIGHT) / SIGHT], dim=1)

    def _update_command(self) -> None:
        self.to_go[:] = torch.minimum(self.to_go, self.way_now())

    def _resample_command(self, env_ids) -> None:
        pass  # place() has done it, when it put the robot at the start

    def _update_metrics(self) -> None:
        pass  # nothing to add: Isaac Lab logs how the episodes end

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


class SteerAction(PreTrainedPolicyAction):
    """Turns actions from -1 to 1 into speeds for the walking policy."""

    cfg: SteerActionCfg

    def __init__(self, cfg: SteerActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        low, high = torch.tensor([cfg.forward, cfg.sideways, cfg.turn], device=self.device).T
        self._middle, self._half = (low + high) / 2, (high - low) / 2

    def actions_for(self, speeds: torch.Tensor) -> torch.Tensor:
        """The actions that ask for these speeds: forward and sideways [m/s], turning [rad/s]."""
        return (speeds - self._middle) / self._half

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = self._middle + self._half * actions.clamp(-1.0, 1.0)


@configclass
class SteerActionCfg(PreTrainedPolicyActionCfg):
    class_type: type = SteerAction
    forward: tuple[float, float] = (-0.2, 0.8)  # [m/s]; backwards it only creeps, at about 0.05
    sideways: tuple[float, float] = (-0.25, 0.25)  # [m/s]
    turn: tuple[float, float] = (-1.0, 1.0)  # [rad/s]


def closeness(env: ManagerBasedRLEnv) -> torch.Tensor:
    """What the policy sees of the laser: 1 at the robot, 0 from ``SIGHT`` on."""
    return 1.0 - scan(env, RAYS).clamp(max=SIGHT) / SIGHT


def progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How fast the robot gets closer to the goal than it has been before [m/s]: walking to and fro pays nothing."""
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
    """Actions of a robot that knows the floor plan, to compare a trained policy with.

    Of 16 places half a metre around it, it walks towards the one from which the way to the goal is shortest.
    """
    goal, robot = env.command_manager.get_term("goal"), env.scene["robot"]
    around = torch.arange(16, device=env.device) * torch.pi / 8
    places = robot.data.root_pos_w.torch[:, None, :2] + 0.5 * torch.stack([around.cos(), around.sin()], dim=1)
    ways = torch.stack([goal.way_from(places[:, k], goal.goal) for k in range(16)], dim=1)
    off = torch.remainder(around[ways.argmin(dim=1)] - robot.data.heading_w.torch + torch.pi, 2 * torch.pi) - torch.pi
    speeds = torch.stack([0.6 * off.cos().clamp(min=0.0) ** 2, torch.zeros_like(off), 1.5 * off], dim=1)
    return env.action_manager.get_term("steer").actions_for(speeds)
