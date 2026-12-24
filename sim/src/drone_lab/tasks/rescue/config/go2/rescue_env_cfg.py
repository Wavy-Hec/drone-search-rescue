"""The Unitree Go2 with Isaac Lab's rough-terrain policy, on the bare survey terrain with one person."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

from drone_lab.tasks.rescue.rescue_env_cfg import DEFAULT_GOAL_XY, apply_rescue_task, person_asset_cfg


@configclass
class RescueGo2EnvCfg(UnitreeGo2RoughEnvCfg):
    """Runs on Newton by default, the engine Isaac Lab trained the policy on."""

    def __post_init__(self):
        super().__post_init__()
        # the ground is flat at the default goal; scripts/rescue_finale.py puts its own person here
        apply_rescue_task(self, person=person_asset_cfg(DEFAULT_GOAL_XY, 0.0))

    def play_mode(self) -> None:
        """Skips the velocity task's play mode, which would shrink the terrain the drone mapped."""
        ManagerBasedRLEnvCfg.play_mode(self)
