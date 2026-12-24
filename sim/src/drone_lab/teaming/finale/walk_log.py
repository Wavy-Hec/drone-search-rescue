"""What is kept of a walk: one row per robot and step (``walk.csv``), and how each robot is doing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .log import log

STUCK_AFTER_S = 30.0
MIN_PROGRESS_M = 0.25  # progress along the route that counts as moving on

FAILURE_TEXT = {"fell": "Fell (out of retries)", "timeout": "Out of time", "stuck": "Stuck"}


class WalkRow(NamedTuple):
    """One line of ``walk.csv`` (m, rad, s; ``_b``: in the robot's frame)."""

    t: float
    env: int
    x: float
    y: float
    z: float
    yaw: float
    vx_b: float
    vy_b: float
    wz_b: float
    cmd_vx: float
    cmd_vy: float
    cmd_wz: float
    progress_m: float
    cross_track_m: float
    dist_goal_m: float
    dist_person_m: float
    falls: int
    mode: str
    est_x: float | None = None  # where the robot thought it was, only written with --localize
    est_y: float | None = None
    est_yaw: float | None = None


class Fall(NamedTuple):
    t: float
    x: float
    y: float
    cause: str


@dataclass
class RobotStates:
    """All robots after one step of the simulator, as arrays with one row per robot."""

    pos: np.ndarray
    yaw: np.ndarray
    velocity: np.ndarray  # in the robot's frame
    yaw_rate: np.ndarray
    command: np.ndarray  # vx, vy, yaw rate
    falls: dict[int, str]  # robot -> what ended its episode
    timed_out: np.ndarray

    @classmethod
    def read(cls, env, command, terminated, truncated) -> RobotStates:
        def array(tensor) -> np.ndarray:
            return tensor.detach().cpu().numpy()

        data = env.scene["robot"].data
        return cls(
            pos=array(data.root_pos_w.torch),
            yaw=array(data.heading_w.torch),
            velocity=array(data.root_lin_vel_b.torch),
            yaw_rate=array(data.root_ang_vel_b.torch)[:, 2],
            command=array(command),
            falls={int(e): termination_causes(env.termination_manager, e) for e in np.flatnonzero(array(terminated))},
            timed_out=array(truncated),
        )


def termination_causes(manager, robot: int) -> str:
    """The terms that ended the robot's last episode, such as ``base_contact+flipped``."""
    # the public get_term() is already cleared by the reset that follows a termination
    fired = manager._last_episode_dones[robot].tolist()
    return "+".join(name for name, on in zip(manager.active_terms, fired, strict=True) if on) or "?"


@dataclass
class RobotWalk:
    """How the walk of one robot goes."""

    falls: list[Fall] = field(default_factory=list)
    reached_t: float | None = None  # when it arrived
    held_t: float | None = None  # when it had stood there for the whole hold
    failure: str = ""  # a key of FAILURE_TEXT
    finished: bool = False
    best_progress_m: float = 0.0
    best_progress_t: float = 0.0

    @property
    def status(self) -> str:
        """The badge in the video, empty while the robot walks."""
        if self.reached_t is not None:
            return f"Reached the person in {self.reached_t:.1f} s"
        return FAILURE_TEXT.get(self.failure, "")

    def finish(self, failure: str = "") -> None:
        self.failure = failure
        self.finished = True

    def start_new_route(self, t: float) -> None:
        """Progress counts from the start of the new route."""
        self.best_progress_m, self.best_progress_t = 0.0, t


class WalkLog:
    """The rows and the robots of one walk. ``term`` is the task's path-following command."""

    def __init__(self, term, start_pos: np.ndarray, step_dt: float, *, retries: int, hold_s: float, localizing: bool):
        self.term = term
        self.step_dt = step_dt
        self.retries = retries
        self.hold_s = hold_s
        self.localizing = localizing
        self.steps = 0
        self.rows: list[WalkRow] = []
        self.robots = [RobotWalk() for _ in start_pos]
        self.last_pos = start_pos.copy()

    @property
    def time_s(self) -> float:
        """Simulated time so far."""
        return self.steps * self.step_dt

    @property
    def walking(self) -> np.ndarray:
        """Which robots are still on their way or holding."""
        return np.array([not walk.finished for walk in self.robots])

    def rows_of(self, robot: int) -> list[WalkRow]:
        return [row for row in self.rows if row.env == robot]

    def update(self, states: RobotStates) -> None:
        for robot, walk in enumerate(self.robots):
            if not walk.finished:
                self._update_robot(robot, walk, states)
        self.last_pos = states.pos.copy()

    def _update_robot(self, e: int, walk: RobotWalk, states: RobotStates) -> None:
        t, term, pos = self.time_s, self.term, states.pos[e]
        if e in states.falls:
            self._add_fall(e, walk, t, states.falls[e])
            if walk.finished:
                return
        elif states.timed_out[e]:
            # The time-out has already put the robot back at the start: that pose is not where it stopped.
            walk.finish("" if walk.reached_t is not None else "timeout")
            return

        to_person = float(np.linalg.norm(pos[:2] - term.person_xy))
        if term.goal_reached[e] and walk.reached_t is None:
            walk.reached_t = t
            log(f"robot {e} reached the person at t={t:.1f} s ({to_person:.2f} m from them)")
        if term.progress_s[e] > walk.best_progress_m + MIN_PROGRESS_M:
            walk.best_progress_m, walk.best_progress_t = term.progress_s[e], t
        elif walk.reached_t is None and t - walk.best_progress_t > STUCK_AFTER_S:
            walk.finish("stuck")
            log(f"robot {e} made no progress for {STUCK_AFTER_S:.0f} s at t={t:.1f} s: stuck")
            return

        estimate = ()
        if self.localizing:
            estimate = (float(term.follow_xy[e, 0]), float(term.follow_xy[e, 1]), float(term.follow_yaw[e]))
        row = WalkRow(
            t,
            e,
            *pos,
            states.yaw[e],
            *states.velocity[e, :2],
            states.yaw_rate[e],
            *states.command[e],
            term.progress_s[e],
            term.cross_track[e],
            term.distance_to_goal[e],
            to_person,
            len(walk.falls),
            term.modes[e],
            *estimate,
        )
        self.rows.append(row)
        if walk.reached_t is not None and t - walk.reached_t >= self.hold_s:
            walk.held_t = t
            walk.finish()

    def _add_fall(self, e: int, walk: RobotWalk, t: float, cause: str) -> None:
        # the reset has already moved the robot, so it fell where it was one step ago
        x, y = (float(v) for v in self.last_pos[e, :2])
        walk.falls.append(Fall(t, x, y, cause))
        if len(walk.falls) > self.retries:
            walk.finish("fell")
        log(
            f"robot {e} fell at t={t:.1f} s at ({x:.1f}, {y:.1f}), progress {walk.best_progress_m:.1f} / "
            f"{self.term.routes[e].length:.1f} m, cause {cause} -> "
            + ("out of retries" if walk.finished else "respawn")
        )

    def progress_line(self, states: RobotStates) -> str:
        """How robot 0 is doing, for the log."""
        term = self.term
        vx, vy, wz = states.command[0]
        line = (
            f"t={self.time_s:6.1f} s  progress {term.progress_s[0]:5.1f}/{term.routes[0].length:.1f} m  "
            f"to go {term.distance_to_goal[0]:5.1f} m  cmd ({vx:+.2f}, {vy:+.2f}, {wz:+.2f})  "
            f"mode {term.modes[0]}  falls {len(self.robots[0].falls)}"
        )
        if self.localizing:
            line += f"  pose error {np.hypot(*(term.follow_xy[0] - states.pos[0, :2])):.2f} m"
        return line

    def plot_data(self, robot: int) -> dict:
        """The walk of one robot as :func:`~drone_lab.teaming.plots.plot_walk` takes it."""
        rows = self.rows_of(robot)
        return {
            "t": np.array([r.t for r in rows]),
            "x": np.array([r.x for r in rows]),
            "y": np.array([r.y for r in rows]),
            "speed": np.array([math.hypot(r.vx_b, r.vy_b) for r in rows]),
            "cmd_vx": np.array([r.cmd_vx for r in rows]),
            "dist_goal": np.array([r.dist_goal_m for r in rows]),
            "falls": [(f.t, f.x, f.y) for f in self.robots[robot].falls],
        }

    def write_csv(self, path: Path) -> None:
        columns = WalkRow._fields if self.localizing else WalkRow._fields[:-3]
        with open(path, "w") as fh:
            fh.write(",".join(columns) + "\n")
            for row in self.rows:
                cells = row[: len(columns)]
                fh.write(",".join(f"{v:.4f}" if isinstance(v, float | np.floating) else str(v) for v in cells) + "\n")
