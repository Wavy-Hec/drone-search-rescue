"""Pure-pursuit follower: command limits, steering signs, goal handling, progress, closed-loop tracking.

* without a final leg (or with one shorter than the look-ahead) every output is the one recorded with the follower
  before final legs existed (``tests/data/follower_outputs.json``, within 1e-9); a leg of 0 m is no leg with a
  look-ahead of 0 too;
* with a final leg: the target point runs on past the end along the leg, the slow-down counts along the path, the
  robot stops at the line across the leg's end; closed loop, after a 90 deg turn onto a 2 m leg it ends on the stop
  line facing along the leg, and it never drives on towards the person once it has stopped; beside the leg it stops
  at the line where the circle around the end would have let it drive past it; a leg that ends where it starts takes
  the direction of the path's end.

numpy only (runs in env_isaaclab with ``python tests/test_teaming_follower.py`` or under pytest).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from _runner import main_for
from _world import Walker


def _line(length=10.0, ds=0.1):
    x = np.arange(0.0, length + 1e-9, ds)
    return np.column_stack([x, np.zeros_like(x)])


def _s_curve():
    t = np.linspace(0.0, 1.0, 400)
    x = 12.0 * t
    y = 1.8 * np.sin(2.0 * np.pi * t)
    return np.column_stack([x, y])


def test_straight_line_drives_forward_at_cruise_speed():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    f = PurePursuitFollower(_line(), FollowerCfg(cruise_speed=0.7))
    out = f.compute(1.0, 0.0, 0.0)
    assert abs(out.vx - 0.7) < 1e-9 and abs(out.vy) < 1e-9 and abs(out.wz) < 1e-9
    assert out.mode == "track" and not out.done
    assert abs(out.progress_m - 1.0) < 1e-6 and abs(out.cross_track_m) < 1e-9
    assert abs(out.target_xy[0] - 1.8) < 1e-6


def test_steering_signs_and_lateral_pull():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    cfg = FollowerCfg(lateral_gain=0.6, max_lateral_speed=0.25)
    # robot 0.4 m left of a path along +x, heading along it: steer right (wz < 0), slide right (vy < 0)
    f = PurePursuitFollower(_line(), cfg)
    out = f.compute(2.0, 0.4, 0.0)
    assert out.wz < 0 and out.vy < 0 and out.cross_track_m < 0
    assert abs(out.vy + 0.24) < 1e-9  # 0.6 * 0.4 m
    # mirrored on the right
    f = PurePursuitFollower(_line(), cfg)
    out = f.compute(2.0, -0.4, 0.0)
    assert out.wz > 0 and out.vy > 0 and out.cross_track_m > 0
    # heading 0.6 rad to the left of the path: turn right while driving (still under the turn-in-place angle)
    f = PurePursuitFollower(_line(), cfg)
    out = f.compute(2.0, 0.0, 0.6)
    assert out.mode == "track" and out.wz < 0 and 0.0 < out.vx < cfg.cruise_speed


def test_turns_in_place_when_facing_away():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    cfg = FollowerCfg(turn_in_place_rad=1.0, turn_exit_rad=0.5, turn_gain=1.2)
    f = PurePursuitFollower(_line(), cfg)
    out = f.compute(2.0, 0.0, math.pi - 0.3)  # facing backwards, path to the right-hand side behind
    assert out.mode == "turn" and out.vx == 0.0 and out.vy == 0.0 and abs(out.wz) == 1.0
    # hysteresis: stays in turn mode until the error drops below turn_exit_rad
    out = f.compute(2.0, 0.0, 0.8)
    assert out.mode == "turn" and out.wz < 0
    out = f.compute(2.0, 0.0, 0.3)
    assert out.mode == "track" and out.vx > 0


def test_commands_always_within_the_policy_ranges():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower, VelocityLimits

    rng = np.random.default_rng(7)
    for limits in (VelocityLimits(), VelocityLimits((-0.5, 0.6), (-0.2, 0.2), (-0.4, 0.4))):
        cfg = FollowerCfg(cruise_speed=2.0, max_lateral_speed=1.0, lateral_gain=5.0, turn_gain=10.0, limits=limits)
        f = PurePursuitFollower(_s_curve(), cfg)
        for _ in range(500):
            x, y = rng.uniform(-2, 14), rng.uniform(-4, 4)
            out = f.compute(x, y, rng.uniform(-math.pi, math.pi))
            assert limits.lin_vel_x[0] - 1e-12 <= out.vx <= limits.lin_vel_x[1] + 1e-12
            assert limits.lin_vel_y[0] - 1e-12 <= out.vy <= limits.lin_vel_y[1] + 1e-12
            assert limits.ang_vel_z[0] - 1e-12 <= out.wz <= limits.ang_vel_z[1] + 1e-12
            f.reset(rng.uniform(0, f.length))


def test_goal_reached_stops_and_stays_done():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    cfg = FollowerCfg(goal_tolerance_m=0.3)
    f = PurePursuitFollower(_line(4.0), cfg)
    out = f.compute(3.0, 0.0, 0.0)
    assert not out.done and out.vx >= cfg.min_speed  # slows down near the goal but keeps moving
    assert out.vx < cfg.cruise_speed
    out = f.compute(3.85, 0.05, 0.0)
    assert out.done and (out.vx, out.vy, out.wz) == (0.0, 0.0, 0.0) and out.mode == "goal"
    out = f.compute(3.0, 0.5, 1.0)  # pushed away afterwards: stays done (stand still)
    assert out.done and out.vx == 0.0
    f.reset()
    assert not f.done and f.progress == 0.0


def test_progress_is_monotonic_and_windowed():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    # a U-turn: the return leg passes 1 m from the outbound leg
    out_leg = np.column_stack([np.linspace(0, 6, 61), np.zeros(61)])
    back = np.column_stack([np.linspace(6, 0, 61), np.ones(61)])
    path = np.vstack([out_leg, [[6.0, 0.5]], back])
    f = PurePursuitFollower(path, FollowerCfg(search_ahead_m=2.5))
    out = f.compute(1.0, 0.6, 0.0)  # closer to the return leg, but that is far ahead along the path
    assert out.progress_m < 2.0
    p1 = out.progress_m
    out = f.compute(0.5, 0.0, 0.0)  # moving backwards does not reduce progress
    assert out.progress_m >= p1 - 1e-12
    f.reset(10.0)
    out = f.compute(4.0, 1.0, math.pi)  # on the return leg after a respawn there
    assert 10.0 <= out.progress_m < 12.0


def _simulate(path, cfg, x, y, yaw, dt=0.02, steps=4000, lag=0.15):
    """Kinematic robot with a first-order velocity lag (like a legged robot) under the follower."""
    from drone_lab.teaming.follower import PurePursuitFollower

    f = PurePursuitFollower(path, cfg)
    v = np.zeros(3)
    max_ct = 0.0
    log = []
    for k in range(steps):
        out = f.compute(x, y, yaw)
        log.append((out.vx, out.vy, out.wz))
        if out.done:
            return True, k * dt, max_ct, np.array(log), f
        v += (np.array([out.vx, out.vy, out.wz]) - v) * min(1.0, dt / lag)
        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * v[0] - s * v[1]) * dt
        y += (s * v[0] + c * v[1]) * dt
        yaw += v[2] * dt
        if k * dt > 2.0:
            max_ct = max(max_ct, abs(out.cross_track_m))
    return False, steps * dt, max_ct, np.array(log), f


def test_closed_loop_tracks_an_s_curve_to_the_goal():
    from drone_lab.teaming.follower import FollowerCfg

    path = _s_curve()
    cfg = FollowerCfg(cruise_speed=0.7, lookahead_m=0.8)
    ok, t, max_ct, log, f = _simulate(path, cfg, x=0.0, y=-0.3, yaw=0.9)
    assert ok, "did not reach the goal"
    length = f.length
    assert t < 1.6 * length / cfg.cruise_speed + 3.0, (t, length)
    assert max_ct < 0.3, max_ct
    assert np.all(np.abs(log) <= 1.0 + 1e-12)
    # started facing 50 deg off the path: it turns while driving instead of on the spot
    ok2, _, _, log2, _ = _simulate(path, cfg, x=0.0, y=0.0, yaw=math.pi)  # facing backwards: turns on the spot first
    assert ok2 and log2[0][0] == 0.0 and abs(log2[0][2]) > 0.5


# --------------------------------------------------------------------------- outputs recorded before final legs
RECORDED = Path(__file__).resolve().parent / "data" / "follower_outputs.json"
"""The outputs of :func:`_recorded_walk` on each of :func:`_recorded_paths`, recorded without a final leg (the file
says with which follower)."""

TOLERANCE = 1e-9
"""Largest difference from a recorded output [m, m/s, rad, rad/s]: the outputs go through the C library's sin, cos
and atan2, which another platform may round differently in the last bit."""

SIDE_M = (0.0, 0.1875, -0.25, 0.125, -0.0625, 0.3125, -0.125, 0.0)
"""Sideways offsets of the recorded poses from the path, in turn [m]."""

TURN_RAD = (0.0, -0.25, 0.375, -0.5, 0.125, 0.0, 0.5625, -0.1875)
"""Heading offsets of the recorded poses from the path's direction, in turn [rad]."""

MODES = ("track", "turn", "goal")


def _on_grid(v, step: float) -> np.ndarray:
    return np.round(np.asarray(v, dtype=float) / step) * step


def _corner(first_m=6.0, leg_m=2.0, ds=0.1):
    """Along +y up to the origin, a sharp 90 deg turn, then ``leg_m`` straight along +x."""
    a = np.arange(0.0, first_m + 1e-9, ds)
    b = np.arange(ds, leg_m + 1e-9, ds)
    return np.vstack([np.column_stack([np.zeros_like(a), a - first_m]), np.column_stack([b, np.zeros_like(b)])])


def _recorded_paths() -> dict[str, np.ndarray]:
    """The paths of the recording, their points on a 1/1024 m grid (see :func:`_recorded_walk`)."""
    out_leg = np.column_stack([np.arange(0.0, 6.0 + 1e-9, 0.125), np.zeros(49)])
    back = np.column_stack([np.arange(6.0, -1e-9, -0.125), np.ones(49)])
    return {
        "line": _line(6.0, 0.125),
        "corner": _corner(4.0, 2.0, 0.125),
        "u_turn": np.vstack([out_leg, [[6.0, 0.5]], back]),
        "s_curve": _on_grid(_s_curve(), 1.0 / 1024.0),
    }


def _recorded_walk(path: np.ndarray, cfg=None, **final_leg) -> np.ndarray:
    """The follower's outputs at a fixed sequence of poses along ``path``, ``(poses, 11)``.

    A pose every 0.25 m along the path, pushed sideways and turned in the patterns of :data:`SIDE_M` and
    :data:`TURN_RAD`; facing backwards for two poses halfway (the robot turns on the spot), then at the end of the
    path (it stops), pushed back from there (it stays done), and two poses halfway after a reset to there. The poses
    lie on a 1/64 grid [m, rad] and the paths' points on a 1/1024 m grid, so the poses are the same on every machine
    and the follower's norms and dot products are exact; only its sin, cos and atan2 come from the C library
    (:data:`TOLERANCE`). Per pose 11 values: the command, progress, cross-track and heading errors, distance to the
    goal, target point, done and mode. ``cfg``: the follower's settings (default:
    :class:`~drone_lab.teaming.follower.FollowerCfg`); ``final_leg``: keyword arguments for the follower (none: the
    call as it was before final legs).
    """
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    grid = 1.0 / 64.0
    seg = np.diff(path, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
    poses = []
    for k, sk in enumerate(np.arange(0.0, s[-1], 0.25)):
        i = min(int(np.searchsorted(s, sk, side="right")) - 1, len(seg) - 1)
        tangent = math.atan2(seg[i, 1], seg[i, 0])
        xy = np.array([np.interp(sk, s, path[:, 0]), np.interp(sk, s, path[:, 1])])
        xy += SIDE_M[k % 8] * np.array([-math.sin(tangent), math.cos(tangent)])
        poses.append((*_on_grid(xy, grid), float(_on_grid(tangent + TURN_RAD[k % 8], grid))))
    half = len(poses) // 2
    for k in (half, half + 1):
        x, y, yaw = poses[k]
        poses[k] = (x, y, float(_on_grid(yaw + math.pi, grid)))
    (x_end, y_end), yaw_end = path[-1], poses[-1][2]
    pushed = _on_grid([x_end - 0.5 * math.cos(yaw_end), y_end - 0.5 * math.sin(yaw_end) + 0.25], grid)
    poses += [(x_end, y_end, yaw_end), (*pushed, yaw_end)]

    f = PurePursuitFollower(path, cfg or FollowerCfg(), **final_leg)
    rows = []
    for k, (x, y, yaw) in enumerate([*poses, poses[half - 1], poses[half + 2]]):
        if k == len(poses):
            f.reset(f.length / 2)
        o = f.compute(x, y, yaw)
        rows.append(
            [o.vx, o.vy, o.wz, o.progress_m, o.cross_track_m, o.heading_error_rad, o.distance_to_goal_m, *o.target_xy]
            + [float(o.done), float(MODES.index(o.mode))]
        )
    return np.asarray(rows, dtype=float)


def test_without_a_final_leg_every_output_is_as_recorded_before_final_legs():
    from drone_lab.teaming.follower import FollowerCfg

    recorded = json.loads(RECORDED.read_text())["paths"]
    assert sorted(recorded) == sorted(_recorded_paths())
    lookahead = FollowerCfg().lookahead_m
    for name, path in _recorded_paths().items():
        expected = np.array(recorded[name], dtype=float)
        # the walk goes through every mode: driving, turning on the spot, stopped
        assert expected.shape[1] == 11 and set(expected[:, 10]) == {0.0, 1.0, 2.0}, name
        for final_leg in ({}, {"final_leg_m": 0.0}, {"final_leg_m": 0.5}, {"final_leg_m": lookahead - 1e-9}):
            rows = _recorded_walk(path, **final_leg)
            assert rows.shape == expected.shape, (name, final_leg)
            # done and the mode exactly, every other output within the tolerance
            assert np.array_equal(rows[:, 9:], expected[:, 9:]), (name, final_leg)
            error = float(np.abs(rows - expected).max())
            assert error <= TOLERANCE, (name, final_leg, error)


def test_a_final_leg_of_0_m_is_no_leg_with_any_look_ahead():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    for lookahead in (0.0, 0.3):
        cfg = FollowerCfg(lookahead_m=lookahead)
        assert not PurePursuitFollower(_line(6.0), cfg, final_leg_m=0.0).stops_at_line, lookahead
        assert PurePursuitFollower(_line(6.0), cfg, final_leg_m=0.5).stops_at_line, lookahead
        for name, path in _recorded_paths().items():
            assert np.array_equal(_recorded_walk(path, cfg, final_leg_m=0.0), _recorded_walk(path, cfg)), name


# --------------------------------------------------------------------------------------------------- final leg
def test_a_final_leg_runs_the_target_on_past_the_end_and_stops_at_a_line():
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    cfg = FollowerCfg()
    path = _line(6.0)
    plain, leg = PurePursuitFollower(path, cfg), PurePursuitFollower(path, cfg, final_leg_m=2.0)
    assert not plain.stops_at_line and leg.stops_at_line and np.allclose(leg.leg_direction, (1.0, 0.0))
    assert not PurePursuitFollower(path, cfg, final_leg_m=cfg.lookahead_m - 0.01).stops_at_line
    short = PurePursuitFollower(_line(1.0), cfg, final_leg_m=2.0)  # a leg longer than the path: the whole path
    assert short.stops_at_line and np.allclose(short.leg_direction, (1.0, 0.0))
    try:
        PurePursuitFollower(path, cfg, final_leg_m=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative final leg must be refused")

    # 0.5 m before the end, 0.2 m to the left: the target runs on along the leg's line instead of resting on its end
    plain.reset(5.0)
    leg.reset(5.0)
    a, b = plain.compute(5.5, 0.2, 0.0), leg.compute(5.5, 0.2, 0.0)
    assert a.target_xy == (6.0, 0.0) and np.allclose(b.target_xy, (6.3, 0.0))
    assert b.mode == "track" and b.wz < 0.0 and abs(b.heading_error_rad) < abs(a.heading_error_rad)
    # the goal is a line across the end: 0.2 m short on the line the robot drives on (the circle stops it there)...
    plain.reset(5.6)
    leg.reset(5.6)
    assert plain.compute(5.8, 0.0, 0.0).done and not leg.compute(5.8, 0.0, 0.0).done
    # ...and 0.04 m short but 0.4 m aside it stops (outside the circle)
    plain.reset(5.6)
    assert not plain.compute(5.96, 0.4, 0.0).done
    out = leg.compute(5.96, 0.4, 0.0)
    assert out.done and (out.vx, out.vy, out.wz) == (0.0, 0.0, 0.0) and out.mode == "goal"
    # wherever it is put afterwards (pushed back, a pose estimate that jumps back) it stays stopped: it never drives on
    # towards the person; a reset (a respawn) sets it walking again
    for x, y, yaw in ((5.0, 0.0, 0.0), (5.9, -0.5, 1.0), (4.0, 1.0, -2.0)):
        out = leg.compute(x, y, yaw)
        assert out.done and (out.vx, out.vy, out.wz) == (0.0, 0.0, 0.0)
    leg.reset(5.0)
    assert not leg.done and not leg.compute(5.0, 0.0, 0.0).done

    # the slow-down counts along the path alone: at the start of a U-turn the end is 1.04 m away in a straight line
    # (where the robot without a final leg slows down) but 12.7 m along the path
    out_leg = np.column_stack([np.linspace(0.0, 6.0, 61), np.zeros(61)])
    back = np.column_stack([np.linspace(6.0, 0.0, 61), np.ones(61)])
    u_turn = np.vstack([out_leg, [[6.0, 0.5]], back])
    slowed = PurePursuitFollower(u_turn, cfg).compute(0.3, 0.0, 0.0)
    assert math.isclose(slowed.vx, cfg.cruise_speed * math.hypot(0.3, 1.0) / cfg.goal_slowdown_m, rel_tol=1e-12)
    assert PurePursuitFollower(u_turn, cfg, final_leg_m=2.0).compute(0.3, 0.0, 0.0).vx == cfg.cruise_speed


@dataclass
class _Walk:
    """A closed-loop walk of :func:`_walk_to_stop`: the robot's pose at every step and the command it got there."""

    follower: Any
    xy: np.ndarray
    yaw: np.ndarray
    command: np.ndarray
    modes: list[str]
    stop: int | None
    """First step with the zero command of the goal (None: the robot never stopped)."""

    def leg_frame(self, end_xy, direction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Along a leg that ends at ``end_xy`` (+ past its stop line) and across it [m], and the heading off the leg's
        ``direction`` [deg], at every step."""
        d = np.asarray(direction, dtype=float)
        rel = self.xy - np.asarray(end_xy, dtype=float)
        off = (self.yaw - math.atan2(d[1], d[0]) + math.pi) % (2.0 * math.pi) - math.pi
        return rel @ d, rel @ np.array([-d[1], d[0]]), np.degrees(np.abs(off))


def _walk_to_stop(path, x, y, yaw, *, final_leg_m=0.0, progress_m=0.0, hold_s=3.0, dt=0.02) -> _Walk:
    """The lagged kinematic robot of the re-planning tests under the follower, from ``(x, y, yaw)`` until it has
    stood ``hold_s`` [s] after stopping (at most 60 s); the follower starts at ``progress_m`` along ``path``."""
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower

    f = PurePursuitFollower(path, FollowerCfg(), final_leg_m)
    f.reset(progress_m)
    robot = Walker(np.array([x, y], dtype=float), yaw)
    xy, yaws, commands, modes, stop = [], [], [], [], None
    for k in range(int(60.0 / dt)):
        out = f.compute(robot.xy[0], robot.xy[1], robot.yaw)
        xy.append(robot.xy.copy())
        yaws.append(robot.yaw)
        commands.append((out.vx, out.vy, out.wz))
        modes.append(out.mode)
        if out.done and stop is None:
            stop = k
        if stop is not None and (k - stop) * dt >= hold_s:
            break
        robot.step(commands[-1], dt)
    return _Walk(f, np.array(xy), np.array(yaws), np.array(commands), modes, stop)


def test_after_a_90_deg_turn_onto_a_final_leg_the_robot_stops_on_the_line_facing_along_it():
    from drone_lab.teaming.follower import FollowerCfg

    cfg = FollowerCfg()
    path = _corner(6.0, 2.0)  # 6 m along +y, then a sharp turn onto a 2 m leg along +x, from the origin to (2, 0)
    person = np.array([3.3, 0.0])  # on the leg's line, beyond its end
    walk = _walk_to_stop(path, 0.0, -6.0, math.pi / 2, final_leg_m=2.0)
    assert walk.stop is not None and "turn" not in walk.modes  # it turns while walking, never on the spot
    along, across, heading = walk.leg_frame(path[-1], (1.0, 0.0))
    stop = walk.stop
    # the command drops to zero once the robot is within the stop tolerance of the line; the velocity lag runs out and
    # it stands on the line, facing along the leg
    assert -cfg.stop_tolerance_m - 0.01 < along[stop] <= -cfg.stop_tolerance_m + 0.01, along[stop]
    assert abs(along[-1]) < 0.02 and abs(across[-1]) < 0.02, (along[-1], across[-1])
    assert heading[stop] < 2.0 and heading[-1] < 2.0, (heading[stop], heading[-1])
    # the turn is over before the slow-down: a low yaw rate over the last 1.2 m
    last = (along > -cfg.goal_slowdown_m) & (np.arange(len(along)) < stop)
    assert np.abs(walk.command[last, 2]).max() < 0.4
    # once stopped it never drives on towards the person: the command stays zero for the whole hold, the robot closes
    # in only by what its velocity lag carries it on (less than the lowest speed times the lag), and then stands still
    assert np.all(walk.command[stop:] == 0.0)
    to_person = np.linalg.norm(walk.xy - person, axis=1)
    assert to_person[stop:].min() > to_person[stop] - cfg.min_speed * Walker.lag_s
    assert np.ptp(to_person[stop + 50 :]) < 1e-3  # from 1 s after the stop
    # without the final leg the circle around the end stops the same walk 0.3 m short of the line
    plain = _walk_to_stop(path, 0.0, -6.0, math.pi / 2)
    assert -cfg.goal_tolerance_m < plain.leg_frame(path[-1], (1.0, 0.0))[0][-1] < -0.25


def test_beside_a_final_leg_the_robot_stops_at_the_line_without_turning_towards_its_end():
    """A robot beside the leg near its end (the jitter of a respawn, a pose estimate off to the side) stops at the
    line. Without the final leg, a robot too far aside to reach the circle around the end turns on the spot towards
    the end point."""
    path = _line(6.0)
    for side in (-0.6, -0.4, 0.4, 0.6):
        walk = _walk_to_stop(path, 5.7, side, 0.0, final_leg_m=2.0, progress_m=5.7)
        along, _, heading = walk.leg_frame(path[-1], (1.0, 0.0))
        assert walk.stop is not None and "turn" not in walk.modes, side
        assert -0.03 < along[-1] < 0.0 and heading.max() < 20.0, (side, along[-1], heading.max())
        assert np.all(walk.command[walk.stop :] == 0.0)
    plain = _walk_to_stop(path, 5.7, 0.6, 0.0, progress_m=5.7)
    assert "turn" in plain.modes and plain.leg_frame(path[-1], (1.0, 0.0))[2][-1] > 45.0


def test_a_final_leg_that_ends_where_it_starts_runs_on_along_the_end_of_the_path():
    """A leg whose start and end coincide, or lie less than a millimetre apart (here a path that ends going once
    round a 1 m square), has no direction of its own: it takes the direction of the path's last segment, and the
    target point runs on along that."""
    from drone_lab.teaming.follower import MIN_LEG_CHORD_M, FollowerCfg, PurePursuitFollower

    lead_in = np.column_stack([np.linspace(-3.0, 0.0, 31), np.zeros(31)])
    side = np.linspace(0.1, 1.0, 10)
    square = np.vstack(
        [
            np.column_stack([side, np.zeros(10)]),
            np.column_stack([np.ones(10), side]),
            np.column_stack([1.0 - side, np.ones(10)]),
            np.column_stack([np.zeros(10), 1.0 - side]),
        ]
    )
    path = np.vstack([lead_in, square])  # 3 m along +x to the origin, then 4 m round the square back to it
    cfg = FollowerCfg()
    for leg_m in (4.0, 4.0 - 0.5 * MIN_LEG_CHORD_M):
        f = PurePursuitFollower(path, cfg, final_leg_m=leg_m)
        assert f.stops_at_line and np.allclose(f.leg_direction, (0.0, -1.0), atol=1e-12), (leg_m, f.leg_direction)
        f.reset(f.length - 0.3)
        out = f.compute(0.0, 0.3, -math.pi / 2)
        assert np.all(np.isfinite([out.vx, out.vy, out.wz, *out.target_xy])) and not out.done
        assert np.allclose(out.target_xy, (0.0, -0.5)), out.target_xy
    # 2 mm apart, the leg keeps the direction from its start to its end
    f = PurePursuitFollower(path, cfg, final_leg_m=4.0 - 2.0 * MIN_LEG_CHORD_M)
    assert np.allclose(f.leg_direction, (-1.0, 0.0))


if __name__ == "__main__":
    main_for(globals(), "test_teaming_follower")
