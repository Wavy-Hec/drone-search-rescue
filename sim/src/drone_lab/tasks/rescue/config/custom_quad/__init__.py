"""Rescue with the custom quadruped of ``quadruped_lab``."""

import gymnasium as gym

gym.register(
    id="DroneLab-Rescue-CustomQuad-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rescue_env_cfg:RescueCustomQuadEnvCfg",
        # walks with checkpoints of Isaac-Velocity-Rough-Custom-Quad-v0
        "rsl_rl_cfg_entry_point": (
            "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg:CustomQuadRoughPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="DroneLab-Rescue-CustomQuad-Rubble-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rescue_rubble_env_cfg:RescueCustomQuadRubbleEnvCfg",
        # walks with checkpoints of Isaac-Velocity-Rubble-Custom-Quad-v0
        "rsl_rl_cfg_entry_point": (
            "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg:CustomQuadRubblePPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
