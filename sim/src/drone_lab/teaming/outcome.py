"""Did a walk rescue the person? The strict success rule of the rescue finale.

A robot *arrives* when the path follower says it reached the end of the route. That alone does not make a rescue:
the robot may tip over right after arriving, the walk may end before it has stood there for the hold, and a route
planned on a drone's pin may end next to the pin rather than next to the real person. A walk is a *strict success*
only when all of these hold:

1. the robot arrived;
2. it did not fall between arriving and the end of the walk;
3. it stood there for the whole hold (the walk was not cut short by a fall out of retries, the time limit or a
   stop);
4. where it stopped is within ``radius_m`` of the centre of the nearest real person (the simulator's ground truth,
   not the pin it walked to).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

NOT_ARRIVED = "not_arrived"
FELL_AFTER_ARRIVAL = "fell_after_arrival"
HOLD_NOT_COMPLETED = "hold_not_completed"
NO_DISTANCE = "no_distance"
TOO_FAR = "too_far"
FAILURE_REASONS = (NOT_ARRIVED, FELL_AFTER_ARRIVAL, HOLD_NOT_COMPLETED, NO_DISTANCE, TOO_FAR)
"""Why a walk is not a strict success, in the order :func:`strict_success` checks them."""


def falls_after(arrival_t: float | None, fall_times: Sequence[float]) -> int:
    """Falls at or after the arrival time (a fall in the step of the arrival counts); 0 without an arrival."""
    if arrival_t is None or math.isnan(arrival_t):
        return 0
    return sum(t >= arrival_t for t in fall_times)


def strict_success(
    arrival_t: float | None,
    fall_times: Sequence[float],
    hold_completed: bool,
    distance_m: float | None,
    radius_m: float,
) -> tuple[bool, str]:
    """``(success, reason)`` of one walk; ``reason`` is ``""`` on success, else the first of :data:`FAILURE_REASONS`
    that applies.

    ``arrival_t``: sim time of the arrival [s] (None or NaN: never arrived). ``fall_times``: sim times of all falls
    [s]. ``hold_completed``: the robot stood at the goal for the whole hold. ``distance_m``: final distance from the
    robot to the centre of the nearest real person [m] (None or NaN: unknown, which fails the rule).
    """
    if arrival_t is None or math.isnan(arrival_t):
        return False, NOT_ARRIVED
    if falls_after(arrival_t, fall_times):
        return False, FELL_AFTER_ARRIVAL
    if not hold_completed:
        return False, HOLD_NOT_COMPLETED
    if distance_m is None or math.isnan(distance_m):
        return False, NO_DISTANCE
    if distance_m > radius_m:
        return False, TOO_FAR
    return True, ""
