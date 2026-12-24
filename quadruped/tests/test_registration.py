# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The registered tasks and their settings files."""

import pytest

pytest.importorskip("isaaclab_tasks")
gym = pytest.importorskip("gymnasium")

import quadruped_lab.tasks  # noqa: F401  (registers the tasks)

CFG = "quadruped_lab.tasks.locomotion.config.custom_quad"
# task: (environment, rsl-rl settings, skrl settings)
TASKS = {
    "Isaac-Velocity-Flat-Custom-Quad-v0": (
        f"{CFG}.flat_env_cfg:CustomQuadFlatEnvCfg",
        f"{CFG}.agents.rsl_rl_ppo_cfg:CustomQuadFlatPPORunnerCfg",
        f"{CFG}.agents:skrl_flat_ppo_cfg.yaml",
    ),
    "Isaac-Velocity-Rough-Custom-Quad-v0": (
        f"{CFG}.rough_env_cfg:CustomQuadRoughEnvCfg",
        f"{CFG}.agents.rsl_rl_ppo_cfg:CustomQuadRoughPPORunnerCfg",
        f"{CFG}.agents:skrl_rough_ppo_cfg.yaml",
    ),
    "Isaac-Velocity-Rubble-Custom-Quad-v0": (
        f"{CFG}.rubble_env_cfg:CustomQuadRubbleEnvCfg",
        f"{CFG}.agents.rsl_rl_ppo_cfg:CustomQuadRubblePPORunnerCfg",
        None,
    ),
    "Isaac-Velocity-Rough-Depth-Custom-Quad-v0": (
        f"{CFG}.rough_env_depth_cfg:CustomQuadRoughDepthEnvCfg",
        f"{CFG}.agents.rsl_rl_ppo_cfg:CustomQuadRoughDepthPPORunnerCfg",
        None,
    ),
}


def test_only_these_tasks_are_registered() -> None:
    """No task is missing here, and none is left over."""
    registered = {
        spec.id
        for spec in gym.registry.values()
        if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("quadruped_lab.tasks")
    }
    assert registered == set(TASKS)


@pytest.mark.parametrize("task_id", TASKS)
def test_task_registration(task_id: str) -> None:
    """Every task names the right settings."""
    env_cfg, rsl_rl_cfg, skrl_cfg = TASKS[task_id]
    spec = gym.spec(task_id)
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == env_cfg
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == rsl_rl_cfg
    assert spec.kwargs.get("skrl_cfg_entry_point") == skrl_cfg
    assert spec.kwargs["default_agent"] == "rsl_rl"
