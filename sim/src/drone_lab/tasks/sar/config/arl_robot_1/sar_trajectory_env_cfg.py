"""The search-and-rescue task, flown by a policy trained on the trajectory-tracking task."""

from __future__ import annotations

from isaaclab.utils import configclass

from drone_lab.tasks.survey.config.arl_robot_1.survey_trajectory_env_cfg import (
    SurveyTrajectoryObservationsCfg,
    configure_trajectory_carrot,
)

from .sar_env_cfg import SarEnvCfg


@configclass
class SarTrajectoryEnvCfg(SarEnvCfg):
    """``SarEnvCfg`` with the inputs and the carrot of a trajectory-tracking policy."""

    observations: SurveyTrajectoryObservationsCfg = SurveyTrajectoryObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_trajectory_carrot(self.commands.survey_target)
