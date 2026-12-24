"""Every task is registered with the right settings classes."""

from __future__ import annotations

import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("isaaclab_tasks")

SURVEY = "drone_lab.tasks.survey.config.arl_robot_1"
SAR = "drone_lab.tasks.sar.config.arl_robot_1"
TRACK = "drone_lab.tasks.track_trajectory.config.arl_robot_1"
RESCUE = "drone_lab.tasks.rescue.config"
CUSTOM_QUAD_AGENTS = "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg"

SURVEY_AGENT = f"{SURVEY}.agents.rsl_rl_ppo_cfg:SurveyPPORunnerCfg"
TRACK_AGENT = f"{TRACK}.agents.rsl_rl_ppo_cfg:TrackTrajectoryPPORunnerCfg"

# task: (settings of the environment, settings of the policy)
TASKS = {
    "DroneLab-Rescue-CustomQuad-v0": (
        f"{RESCUE}.custom_quad.rescue_env_cfg:RescueCustomQuadEnvCfg",
        f"{CUSTOM_QUAD_AGENTS}:CustomQuadRoughPPORunnerCfg",
    ),
    "DroneLab-Rescue-CustomQuad-Rubble-v0": (
        f"{RESCUE}.custom_quad.rescue_rubble_env_cfg:RescueCustomQuadRubbleEnvCfg",
        f"{CUSTOM_QUAD_AGENTS}:CustomQuadRubblePPORunnerCfg",
    ),
    "DroneLab-Rescue-Go2-v0": (
        f"{RESCUE}.go2.rescue_env_cfg:RescueGo2EnvCfg",
        "isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg:UnitreeGo2RoughPPORunnerCfg",
    ),
    "DroneLab-SAR-ARL-Robot-1-v0": (f"{SAR}.sar_env_cfg:SarEnvCfg", SURVEY_AGENT),
    "DroneLab-SAR-Trajectory-ARL-Robot-1-v0": (f"{SAR}.sar_trajectory_env_cfg:SarTrajectoryEnvCfg", TRACK_AGENT),
    "DroneLab-Survey-ARL-Robot-1-v0": (f"{SURVEY}.survey_env_cfg:SurveyEnvCfg", SURVEY_AGENT),
    "DroneLab-Survey-Trajectory-ARL-Robot-1-v0": (
        f"{SURVEY}.survey_trajectory_env_cfg:SurveyTrajectoryEnvCfg",
        TRACK_AGENT,
    ),
    "DroneLab-TrackTrajectory-ARL-Robot-1-v0": (f"{TRACK}.track_trajectory_env_cfg:TrackTrajectoryEnvCfg", TRACK_AGENT),
}


def test_task_registrations():
    import drone_lab.tasks  # noqa: F401

    ours = {k for k, s in gym.registry.items() if str(s.kwargs.get("env_cfg_entry_point", "")).startswith("drone_lab")}
    assert ours == set(TASKS)
    for task, (env_cfg, agent_cfg) in TASKS.items():
        spec = gym.spec(task)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv", task
        assert spec.kwargs["env_cfg_entry_point"] == env_cfg, task
        assert spec.kwargs["rsl_rl_cfg_entry_point"] == agent_cfg, task
        assert spec.kwargs["default_agent"] == "rsl_rl", task


def test_external_callback_registers_tasks():
    from drone_lab.register import register_tasks

    assert register_tasks() is None  # for the isaaclab command line: no argument used up
    assert set(TASKS) <= set(gym.registry)
