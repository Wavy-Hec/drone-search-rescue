# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Records what happens in the episodes of a velocity task, for ``eval_policy.py``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

JOINT_GROUPS = ("hip", "thigh", "calf")
CONTACT_FORCE = 1.0  # a body touches the ground above this force [N]


class EpisodeRecorder:
    """One record per episode, for the first ``episodes`` episodes of every env.

    Call :meth:`after_step` after every step. The values of a running episode are summed over its steps. The last step
    only counts for the length and the rewards, because the robot is already reset when that step returns.
    """

    def __init__(self, env: ManagerBasedRLEnv, episodes: int) -> None:
        self.env = env
        self.episodes = episodes
        self.records: list[dict] = []
        self.robot = env.scene["robot"]
        self.contacts = env.scene.sensors["contact_forces"]
        self.scanner = env.scene.sensors.get("height_scanner")  # the flat task has none
        self.reward_names = list(env.reward_manager.active_terms)
        self.feet, _ = self.contacts.find_sensors(".*_foot")
        self.calves, _ = self.contacts.find_sensors(".*_calf")
        self.joints = {
            group: [i for i, name in enumerate(self.robot.joint_names) if f"_{group}_" in name]
            for group in JOINT_GROUPS
        }

        zeros = torch.zeros(env.num_envs, device=env.device)
        self.completed = zeros.long()
        self.length = zeros.long()
        self.tilted = zeros.bool()
        self.min_height = torch.full_like(zeros, math.inf)
        self.rewards = torch.zeros(env.num_envs, len(self.reward_names), device=env.device)
        self.joint_pos = torch.zeros(env.num_envs, self.robot.num_joints, device=env.device)
        self.sums = {
            name: zeros.clone()
            for name in (
                "lin_err",
                "ang_err",
                "cmd_speed",
                "speed",
                "base_height",
                "foot_contact_frac",
                "calf_contact_frac",
                "alive_steps",
                "lean_deg",
                "action_abs_mean",
            )
        }
        self._watch_falls()

    @property
    def done(self) -> bool:
        """Whether every env has finished its episodes."""
        return int(self.completed.min()) >= self.episodes

    def default_joint_pos_deg(self) -> dict[str, float]:
        """Mean default angle of the hips, thighs and calves."""
        return self._group_means_deg(self.robot.data.default_joint_pos.torch[0])

    def _group_means_deg(self, joint_pos: torch.Tensor) -> dict[str, float]:
        return {group: math.degrees(float(joint_pos[ids].mean())) for group, ids in self.joints.items()}

    def _watch_falls(self) -> None:
        """Note which bodies touch the ground whenever the env checks for falls, which it does before the reset."""
        term = self.env.termination_manager.get_term_cfg("base_contact")
        bodies = list(term.params["sensor_cfg"].body_ids)
        names = [self.contacts.body_names[i] for i in bodies]
        self.trunk = [i for i, name in enumerate(names) if name == "trunk"]
        self.thighs = [i for i, name in enumerate(names) if name.endswith("_thigh")]
        self.fall_contacts = torch.zeros(self.env.num_envs, len(bodies), dtype=torch.bool, device=self.env.device)
        check = term.func

        def check_and_note(env: ManagerBasedRLEnv, **params: object) -> torch.Tensor:
            forces = torch.linalg.norm(self.contacts.data.net_normal_forces_w_history.torch[:, :, bodies], dim=-1)
            self.fall_contacts.copy_(forces.max(dim=1)[0] > params["threshold"])
            return check(env, **params)

        term.func = check_and_note

    def after_step(self, command: torch.Tensor, actions: torch.Tensor, dones: torch.Tensor) -> None:
        """Add a step. ``command`` is the one the policy saw, before the step."""
        self.length += 1
        self.rewards += self.env.reward_manager._step_reward * self.env.step_dt

        data = self.robot.data
        velocity, turn = data.root_lin_vel_b.torch[:, :2], data.root_ang_vel_b.torch[:, 2]
        up = -data.projected_gravity_b.torch[:, 2]  # cosine of the angle between the trunk and upright
        height = self._height_above_ground()
        forces = torch.linalg.norm(self.contacts.data.net_normal_forces_w.torch, dim=-1)
        values = {
            "lin_err": torch.linalg.norm(command[:, :2] - velocity, dim=1),
            "ang_err": torch.abs(command[:, 2] - turn),
            "cmd_speed": torch.linalg.norm(command[:, :2], dim=1),
            "speed": torch.linalg.norm(velocity, dim=1),
            "base_height": torch.nan_to_num(height),
            "foot_contact_frac": (forces[:, self.feet] > CONTACT_FORCE).float().mean(dim=1),
            "calf_contact_frac": (forces[:, self.calves] > CONTACT_FORCE).float().mean(dim=1),
            "alive_steps": 1.0,
            "lean_deg": torch.rad2deg(torch.acos(up.clamp(-1.0, 1.0))),
            "action_abs_mean": actions.abs().mean(dim=1),
        }
        alive = ~dones
        for name, value in values.items():
            self.sums[name] += value * alive.float()
        self.joint_pos += data.joint_pos.torch * alive.float().unsqueeze(1)
        self.tilted |= alive & (up < 0.5)
        lowest = torch.minimum(self.min_height, torch.nan_to_num(height, nan=math.inf))
        self.min_height = torch.where(alive, lowest, self.min_height)

        if dones.any():
            self._finish(dones.nonzero().squeeze(-1))

    def _height_above_ground(self) -> torch.Tensor:
        """Height of the trunk above the median of the scanned ground, NaN where the scan met nothing."""
        height = self.robot.data.root_pos_w.torch[:, 2]
        if self.scanner is None:
            return height
        hits = self.scanner.data.ray_hits_w.torch[..., 2]
        return height - torch.nanmedian(torch.where(torch.isfinite(hits), hits, torch.nan), dim=1).values

    def _finish(self, envs: torch.Tensor) -> None:
        """Turn the sums of the given envs into records and start their next episodes."""
        terminations = self.env.termination_manager
        fell, timed_out = terminations.get_term("base_contact"), terminations.get_term("time_out")
        steps = self.sums["alive_steps"].clamp(min=1)
        means = {name: (total / steps).tolist() for name, total in self.sums.items() if name != "alive_steps"}
        joint_pos = (self.joint_pos / steps.unsqueeze(1)).cpu()
        for env in envs.tolist():
            if int(self.completed[env]) >= self.episodes:
                continue
            base_contact = bool(fell[env])
            self.records.append(
                {
                    "env": env,
                    "episode": int(self.completed[env]),
                    "length_steps": int(self.length[env]),
                    "length_s": int(self.length[env]) * self.env.step_dt,
                    "base_contact": base_contact,
                    "time_out": bool(timed_out[env]),
                    "tilt_gt_60deg": bool(self.tilted[env]),
                    **{name: mean[env] for name, mean in means.items()},
                    "alive_steps": float(self.sums["alive_steps"][env]),
                    "reward_sum": dict(zip(self.reward_names, self.rewards[env].tolist(), strict=True)),
                    "joint_pos_mean_deg": self._group_means_deg(joint_pos[env]),
                    "min_base_height": float(self.min_height[env]),
                    "bc_trunk": base_contact and bool(self.fall_contacts[env, self.trunk].any()),
                    "bc_thigh": base_contact and bool(self.fall_contacts[env, self.thighs].any()),
                }
            )
        self.completed[envs] += 1
        for buffer in (self.length, self.rewards, self.joint_pos, self.tilted, *self.sums.values()):
            buffer[envs] = 0
        self.min_height[envs] = math.inf
