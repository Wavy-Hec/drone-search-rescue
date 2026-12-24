"""RSL-RL runner of the survey task: the one of Isaac Lab's tracking task, so its checkpoints load unchanged."""

from isaaclab.utils import configclass
from isaaclab_tasks.contrib.drone_arl.track_position_state_based.config.arl_robot_1.agents.rsl_rl_ppo_cfg import (
    TrackPositionNoObstaclesEnvPPORunnerCfg,
)


@configclass
class SurveyPPORunnerCfg(TrackPositionNoObstaclesEnvPPORunnerCfg):
    """For playing checkpoints of ``IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1``, not for training."""
