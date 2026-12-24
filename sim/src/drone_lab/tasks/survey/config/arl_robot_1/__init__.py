"""Survey with the ARL-Robot-1 quadrotor."""

import gymnasium as gym

gym.register(
    id="DroneLab-Survey-ARL-Robot-1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.survey_env_cfg:SurveyEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SurveyPPORunnerCfg",
    },
)

gym.register(
    id="DroneLab-Survey-Trajectory-ARL-Robot-1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.survey_trajectory_env_cfg:SurveyTrajectoryEnvCfg",
        "default_agent": "rsl_rl",
        # flown by a policy trained on the trajectory-tracking task
        "rsl_rl_cfg_entry_point": (
            "drone_lab.tasks.track_trajectory.config.arl_robot_1.agents.rsl_rl_ppo_cfg:TrackTrajectoryPPORunnerCfg"
        ),
    },
)
