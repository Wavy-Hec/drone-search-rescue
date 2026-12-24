"""Pure-pursuit path follower: turns a planned path and the robot's pose into body-frame velocity commands."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_LEG_CHORD_M = 1e-3  # a final leg whose ends are closer than this takes the direction of the path's last segment


@dataclass(frozen=True)
class VelocityLimits:
    """Command ranges the locomotion policy was trained with (Isaac Lab's velocity task: all three are [-1, 1])."""

    lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    ang_vel_z: tuple[float, float] = (-1.0, 1.0)

    def clip(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        return (
            float(np.clip(vx, *self.lin_vel_x)),
            float(np.clip(vy, *self.lin_vel_y)),
            float(np.clip(wz, *self.ang_vel_z)),
        )

    @classmethod
    def from_ranges(cls, ranges: Any) -> VelocityLimits:
        """From an object with the same attributes, such as the ``Ranges`` of Isaac Lab's velocity command."""
        return cls(tuple(ranges.lin_vel_x), tuple(ranges.lin_vel_y), tuple(ranges.ang_vel_z))


@dataclass
class FollowerCfg:
    """Pure-pursuit settings (tuned for a Go2-sized robot on rough ground)."""

    cruise_speed: float = 0.7  # on open, straight stretches [m/s]
    min_speed: float = 0.3  # while driving [m/s]; the policies tend to stand still below about 0.2 m/s
    lookahead_m: float = 0.8  # from the closest path point to the pursuit point, along the path
    max_yaw_rate: float = 0.9  # tight arcs are driven slower to stay below it [rad/s]
    turn_in_place_rad: float = 1.0  # heading error above which the robot turns on the spot
    turn_exit_rad: float = 0.5  # and below which it drives on
    turn_gain: float = 1.2  # yaw rate per heading error when turning on the spot [1/s]
    lateral_gain: float = 0.6  # sideways speed per distance from the path [1/s]
    max_lateral_speed: float = 0.25  # [m/s]
    goal_tolerance_m: float = 0.35  # without a final leg: stop this close to the last point
    stop_tolerance_m: float = 0.05  # with a final leg: stop this far before its end, along the path
    goal_slowdown_m: float = 1.2  # the speed ramps down over this distance to the goal
    search_back_m: float = 0.5  # the closest path point is searched this far behind the last one
    search_ahead_m: float = 2.5  # and this far ahead of it
    limits: VelocityLimits = field(default_factory=VelocityLimits)


@dataclass
class FollowerOutput:
    """One follower step: the command and where the robot is on its path."""

    vx: float
    vy: float
    wz: float
    done: bool
    progress_m: float  # arclength of the closest path point
    cross_track_m: float  # distance to the path, positive when the path is to the robot's left
    heading_error_rad: float  # angle of the pursuit point in the body frame
    distance_to_goal_m: float
    target_xy: tuple[float, float]  # pursuit point in the world
    mode: str  # "track", "turn" (on the spot) or "goal"


class PurePursuitFollower:
    """Follows the path ``(N, 2)`` [m, world] and stops at its end.

    A path may end in a straight final leg of ``final_leg_m``, the approach to a person. The robot then steers along
    the leg's line and stops at the line across its end, instead of within a circle around the last point, so it
    never cuts towards that point from the side. A leg shorter than the look-ahead is ignored.
    """

    def __init__(self, path_xy: np.ndarray, cfg: FollowerCfg | None = None, final_leg_m: float = 0.0):
        self.cfg = cfg or FollowerCfg()
        path = np.asarray(path_xy, dtype=float).reshape(-1, 2)
        if len(path) == 0:
            raise ValueError("empty path")
        if final_leg_m < 0.0:
            raise ValueError(f"final_leg_m must not be negative, not {final_leg_m}")
        repeated = np.linalg.norm(np.diff(path, axis=0), axis=1) <= 1e-9
        self.path = path[np.concatenate([[True], ~repeated])]
        self.seg_len = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.s[-1])
        has_leg = len(self.path) > 1 and final_leg_m > 0.0 and final_leg_m >= self.cfg.lookahead_m
        self.leg_direction = self._leg_direction(final_leg_m) if has_leg else None
        self.reset()

    def _leg_direction(self, final_leg_m: float) -> np.ndarray:
        """Unit vector from the start of the final leg to the end of the path."""
        chord = self.path[-1] - self.point_at(self.length - min(final_leg_m, self.length))
        chord_m = float(np.linalg.norm(chord))
        if chord_m >= MIN_LEG_CHORD_M:
            return chord / chord_m
        tangent = self.tangent_at(self.length)  # the path ends in a loop
        return np.array([math.cos(tangent), math.sin(tangent)])

    @property
    def stops_at_line(self) -> bool:
        """The path has a final leg: the robot stops at the line across its end."""
        return self.leg_direction is not None

    def reset(self, progress_m: float = 0.0) -> None:
        """Start again at ``progress_m`` along the path, e.g. after a respawn."""
        self.progress = float(np.clip(progress_m, 0.0, self.length))
        self.done = False
        self.turning = False

    def point_at(self, s: float) -> np.ndarray:
        """Path point at arclength ``s``, clamped to the ends."""
        return np.array([np.interp(s, self.s, self.path[:, 0]), np.interp(s, self.s, self.path[:, 1])])

    def tangent_at(self, s: float) -> float:
        """Direction of the path at arclength ``s`` [rad]."""
        if len(self.path) == 1:
            return 0.0
        k = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg_len) - 1))
        d = self.path[k + 1] - self.path[k]
        return math.atan2(d[1], d[0])

    def compute(self, x: float, y: float, yaw: float) -> FollowerOutput:
        """Velocity command for the robot at ``(x, y)`` [m] with heading ``yaw`` [rad], in the world frame."""
        c = self.cfg
        pos = np.array([float(x), float(y)])
        goal = self.path[-1]
        goal_distance = float(np.linalg.norm(goal - pos))
        self.progress = max(self.progress, self._closest_progress(pos))
        to_path = self.point_at(self.progress) - pos
        tangent = self.tangent_at(self.progress)
        cross_track = float(-math.sin(tangent) * to_path[0] + math.cos(tangent) * to_path[1])

        if self.done or self._arrived(goal_distance):
            self.done = True
            goal_xy = (float(goal[0]), float(goal[1]))
            return FollowerOutput(0.0, 0.0, 0.0, True, self.progress, cross_track, 0.0, goal_distance, goal_xy, "goal")

        target = self._pursuit_point(self.progress + c.lookahead_m)
        to_target = target - pos
        cy, sy = math.cos(yaw), math.sin(yaw)
        ahead = cy * to_target[0] + sy * to_target[1]
        left = -sy * to_target[0] + cy * to_target[1]
        heading_error = math.atan2(left, ahead)
        self.turning = abs(heading_error) > (c.turn_exit_rad if self.turning else c.turn_in_place_rad)
        if self.turning:
            vx, vy, wz = 0.0, 0.0, c.turn_gain * heading_error
        else:
            # the arc through the target point
            curvature = 2.0 * math.sin(heading_error) / max(math.hypot(ahead, left), 1e-6)
            vx = self._speed(heading_error, curvature, goal_distance)
            wz = vx * curvature
            path_left = -sy * to_path[0] + cy * to_path[1]
            vy = float(np.clip(c.lateral_gain * path_left, -c.max_lateral_speed, c.max_lateral_speed))
        vx, vy, wz = c.limits.clip(vx, vy, wz)
        mode = "turn" if self.turning else "track"
        target_xy = (float(target[0]), float(target[1]))
        return FollowerOutput(
            vx, vy, wz, False, self.progress, cross_track, heading_error, goal_distance, target_xy, mode
        )

    def _closest_progress(self, pos: np.ndarray) -> float:
        """Arclength of the path point closest to ``pos``, searched only around the current progress: the path may
        pass nearby again later on."""
        if len(self.path) == 1:
            return 0.0
        s_lo = max(0.0, self.progress - self.cfg.search_back_m)
        s_hi = self.progress + self.cfg.search_ahead_m
        first = int(np.clip(np.searchsorted(self.s, s_lo, side="right") - 1, 0, len(self.seg_len) - 1))
        last = int(np.clip(np.searchsorted(self.s, s_hi, side="left"), first + 1, len(self.seg_len)))
        a = self.path[first:last]
        d = self.path[first + 1 : last + 1] - a
        t = np.clip(np.einsum("ij,ij->i", pos - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0.0, 1.0)
        distance = np.linalg.norm(a + t[:, None] * d - pos, axis=1)
        s = self.s[first:last] + t * self.seg_len[first:last]
        in_window = (s >= s_lo - 1e-9) & (s <= s_hi + 1e-9)
        if in_window.any():  # a long segment can have its closest point outside the window
            distance = np.where(in_window, distance, np.inf)
        return float(np.clip(s[np.argmin(distance)], s_lo, s_hi))

    def _arrived(self, goal_distance: float) -> bool:
        c = self.cfg
        to_go = self.length - self.progress
        if self.stops_at_line:
            return to_go <= c.stop_tolerance_m
        # the path may pass close to its end on the way there
        return goal_distance <= c.goal_tolerance_m and to_go <= c.goal_tolerance_m + c.lookahead_m

    def _pursuit_point(self, s: float) -> np.ndarray:
        """Path point at arclength ``s``; past the end of a final leg it runs on along the leg's line."""
        if self.leg_direction is None or s <= self.length:
            return self.point_at(s)
        return self.path[-1] + (s - self.length) * self.leg_direction

    def _speed(self, heading_error: float, curvature: float, goal_distance: float) -> float:
        """Forward speed [m/s]: slower when the target is off to the side, on tight arcs and near the goal."""
        c = self.cfg
        speed = c.cruise_speed * max(math.cos(heading_error), 0.0)
        if abs(curvature) > 1e-6:
            speed = min(speed, c.max_yaw_rate / abs(curvature))
        to_go = max(self.length - self.progress, 0.0)
        if not self.stops_at_line:
            to_go = min(goal_distance, to_go)
        speed = min(speed, c.cruise_speed * to_go / c.goal_slowdown_m)
        return max(speed, c.min_speed)
