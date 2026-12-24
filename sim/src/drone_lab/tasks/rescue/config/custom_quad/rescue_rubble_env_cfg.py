"""The custom quadruped with sphere feet and the policy fine-tuned on rubble, on the disaster site."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import CustomQuadRubbleEnvCfg

from .rescue_env_cfg import apply_custom_quad_rescue

# Facing down a slope of 23 deg, the steepest the planner allows, the ground under the hind feet is 0.14 m higher than
# under the trunk. The robot is therefore dropped from 0.65 m instead of 0.5 m. In training it was 0.5 m to 0.7 m.
RESPAWN_HEIGHT_OFFSET = 0.15


@configclass
class RescueCustomQuadRubbleEnvCfg(CustomQuadRubbleEnvCfg):
    """Walks on the sphere feet of ``robot_feet.usd``."""

    def __post_init__(self):
        super().__post_init__()
        apply_custom_quad_rescue(self, spawn_height_offset=RESPAWN_HEIGHT_OFFSET)

    def play_mode(self) -> None:
        """Skips the velocity task's play mode, which would shrink the terrain the drone mapped."""
        ManagerBasedRLEnvCfg.play_mode(self)
