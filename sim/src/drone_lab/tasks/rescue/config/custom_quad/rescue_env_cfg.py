"""The custom quadruped on the disaster site of the drone mission, with its policy converted from Isaac Lab 2.x."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg

from drone_lab.tasks.rescue.rescue_env_cfg import apply_rescue_task
from quadruped_lab.tasks.locomotion.config.custom_quad.rough_env_cfg import CustomQuadRoughEnvCfg


@configclass
class RescuePhysicsCfg(PresetCfg):
    """Isaac Sim PhysX only, the engine of the drone mission."""

    # external forces as in Isaac Lab 2.3.2, where the policy was trained
    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15, enable_external_forces_every_iteration=False)
    default = isaacsim_physx


def apply_custom_quad_rescue(cfg: CustomQuadRoughEnvCfg, spawn_height_offset: float) -> None:
    """Turn a velocity task of the custom quadruped into its rescue task on site 0."""
    apply_rescue_task(cfg, site_seed=0)
    cfg.sim.physics = RescuePhysicsCfg()
    cfg.sim.use_newton_actuators = False  # the motor model then sees the current joint positions, as in 2.x
    cfg.commands.base_velocity.spawn_height_offset = spawn_height_offset


@configclass
class RescueCustomQuadEnvCfg(CustomQuadRoughEnvCfg):
    """Walks on the calves of ``robot.usd``."""

    def __post_init__(self):
        super().__post_init__()
        apply_custom_quad_rescue(self, spawn_height_offset=0.0)  # dropped from 0.719 m, as in training

    def play_mode(self) -> None:
        """Skips the velocity task's play mode, which would shrink the terrain the drone mapped."""
        ManagerBasedRLEnvCfg.play_mode(self)
