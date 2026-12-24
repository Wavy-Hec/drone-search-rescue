"""Search and rescue with the ARL-Robot-1 quadrotor."""

import gymnasium as gym

gym.register(
    id="DroneLab-SAR-ARL-Robot-1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sar_env_cfg:SarEnvCfg",
        "default_agent": "rsl_rl",
        # flown by the same policy as the survey task
        "rsl_rl_cfg_entry_point": "drone_lab.tasks.survey.config.arl_robot_1.agents.rsl_rl_ppo_cfg:SurveyPPORunnerCfg",
    },
)

gym.register(
    id="DroneLab-SAR-Trajectory-ARL-Robot-1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sar_trajectory_env_cfg:SarTrajectoryEnvCfg",
        "default_agent": "rsl_rl",
        # flown by a policy trained on the trajectory-tracking task
        "rsl_rl_cfg_entry_point": (
            "drone_lab.tasks.track_trajectory.config.arl_robot_1.agents.rsl_rl_ppo_cfg:TrackTrajectoryPPORunnerCfg"
        ),
    },
)
