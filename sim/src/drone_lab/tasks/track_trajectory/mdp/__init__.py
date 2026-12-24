"""MDP terms of the trajectory-tracking task (``commands.py`` is loaded by its config, as in the survey task)."""

from .commands_cfg import TrajectoryReferenceCommandCfg
from .track_terms import (
    reference_lookahead,
    reference_position_error,
    reference_too_far,
    reference_tracking_exp,
    reference_velocity_error,
    reference_velocity_exp,
    reset_near_reference,
)
