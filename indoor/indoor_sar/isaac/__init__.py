"""Registers the training task. ``isaaclab train`` finds this through the entry point in ``indoor/pyproject.toml``."""

import gymnasium as gym

gym.register(
    id="Indoor-Navigation-Custom-Quad-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation:NavigationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:NavigationPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
