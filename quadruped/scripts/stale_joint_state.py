# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Measures how old the joint state is that the native actuators read on Isaac Sim PhysX, for ``eval_policy.py``."""

from __future__ import annotations

from collections import defaultdict

import torch
import warp as wp

from isaaclab_physx.assets.articulation.actuator_control import PhysxActuatorControl


class StaleJointState:
    """Refreshes the joint state before every actuator step and notes by how much it was off.

    Isaac Lab 3.0 leaves out this refresh when the joints keep the engine's order. With the mode ``measure`` the old
    state is put back, so the robot moves as it does without this class. With ``fix`` the new one stays.
    """

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.substep = 0  # physics step within the env step, set to 0 by the caller before each env step
        self.differences: dict[int, list[tuple[float, ...]]] = defaultdict(list)
        compute = PhysxActuatorControl.compute_native_actuators

        def refresh_and_compute(control: PhysxActuatorControl, collection: object, dt: float) -> object:
            if control._native_actuator_path_active and control._actuator_runtime is not None:
                self._refresh(control._articulation._data)
            return compute(control, collection, dt)

        PhysxActuatorControl.compute_native_actuators = refresh_and_compute

    def _refresh(self, data: object) -> None:
        if data.has_joint_ordering:
            return
        old_pos, old_vel = wp.to_torch(data._joint_pos.data).clone(), wp.to_torch(data._joint_vel.data).clone()
        data._refresh_joint_pos()
        data._refresh_joint_vel()
        new_pos, new_vel = wp.to_torch(data._joint_pos.data), wp.to_torch(data._joint_vel.data)
        pos, vel = torch.abs(new_pos - old_pos), torch.abs(new_vel - old_vel)
        self.substep += 1
        difference = (float(pos.mean()), float(pos.max()), float(vel.mean()), float(vel.max()))
        self.differences[self.substep].append(difference)
        if self.mode == "measure":
            new_pos.copy_(old_pos)
            new_vel.copy_(old_vel)

    def summary(self) -> dict[str, dict]:
        """Mean and largest difference for each physics step within an env step."""
        result = {}
        for substep, rows in self.differences.items():
            pos_mean, pos_max, vel_mean, vel_max = zip(*rows, strict=True)
            result[f"substep{substep}"] = {
                "calls": len(rows),
                "joint_pos_absdiff_mean_rad": sum(pos_mean) / len(rows),
                "joint_pos_absdiff_max_rad": max(pos_max),
                "joint_vel_absdiff_mean_radps": sum(vel_mean) / len(rows),
                "joint_vel_absdiff_max_radps": max(vel_max),
            }
        return result
