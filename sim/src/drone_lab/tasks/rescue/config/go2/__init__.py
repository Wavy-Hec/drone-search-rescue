"""Rescue with the Unitree Go2."""

import gymnasium as gym

gym.register(
    id="DroneLab-Rescue-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rescue_env_cfg:RescueGo2EnvCfg",
        # walks with checkpoints of Isaac-Velocity-Rough-UnitreeGo2
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg:UnitreeGo2RoughPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
