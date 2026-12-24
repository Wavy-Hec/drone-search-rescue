"""The survey task, flown by a policy trained on the trajectory-tracking task.

The policy gets the 26 inputs it was trained with. The moving reference is the survey carrot.
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from drone_lab.tasks.survey.mdp import SurveyCarrotCommandCfg
from drone_lab.tasks.track_trajectory.config.arl_robot_1.track_trajectory_env_cfg import TrajectoryObservationsCfg

from .survey_env_cfg import COMMAND_NAME, SurveyEnvCfg


@configclass
class SurveyTrajectoryObservationsCfg:
    """The inputs of the trajectory-tracking task, with the survey carrot as the reference."""

    @configclass
    class PolicyCfg(TrajectoryObservationsCfg.PolicyCfg):
        """The training terms without noise, reading the survey command."""

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False
            for term in vars(self).values():
                if isinstance(term, ObsTerm):
                    term.noise = None
            for term in (self.reference_error, self.velocity_error, self.lookahead):
                term.params["command_name"] = COMMAND_NAME

    policy: PolicyCfg = PolicyCfg()


def configure_trajectory_carrot(carrot: SurveyCarrotCommandCfg) -> None:
    """Let the carrot lead by more than for the hover policy and speed up gently.

    In training this policy saw position errors of up to 2 m and a reference without jumps in speed.
    """
    carrot.max_accel = 1.0
    carrot.max_lead = 1.5
    carrot.slow_lead = 1.0


@configclass
class SurveyTrajectoryEnvCfg(SurveyEnvCfg):
    """``SurveyEnvCfg`` with the inputs and the carrot of a trajectory-tracking policy."""

    observations: SurveyTrajectoryObservationsCfg = SurveyTrajectoryObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_trajectory_carrot(self.commands.survey_target)
