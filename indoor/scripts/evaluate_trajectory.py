#!/usr/bin/env python3
"""How far off is a trajectory? Compare it with the truth of a recorded drive.

    python indoor/scripts/evaluate_trajectory.py logs/floor_100.truth.tum mine.tum other.tum

Both files start in the same frame, so the error is how far off the robot would be on its own map. ``--align`` first
moves the trajectory to where it fits the truth best, as ``evo_ape tum -a`` does. That hides a wrong start and shows
only the shape.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MAX_DT = 0.02  # poses this far apart in time are still of the same moment [s]


def read_tum(path: Path) -> np.ndarray:
    """``(N, 4)``: time, x, y, yaw of every line ``t x y z qx qy qz qw``."""
    rows = np.loadtxt(path, ndmin=2)
    return np.column_stack([rows[:, 0], rows[:, 1], rows[:, 2], 2.0 * np.arctan2(rows[:, 6], rows[:, 7])])


def read_log(path: Path) -> tuple[list[float], np.ndarray]:
    """The first line of a recorded drive, and a row ``t, x, y, yaw, ranges ...`` for every scan.

    What a camera has seen is left out. The format is in ``indoor_sar/lidar_log.py``.
    """
    with open(path) as file:
        head = [float(word) for word in file.readline().split()]
        return head, np.loadtxt((line for line in file if not line[0].isalpha()), ndmin=2)


def align(estimate: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, float]:
    """The points ``estimate`` ``(N, 2)`` moved and turned to fit ``truth`` best, and the turn."""
    a, b = estimate - estimate.mean(axis=0), truth - truth.mean(axis=0)
    turn = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(turn), np.sin(turn)
    return a @ np.array([[c, s], [-s, c]]) + truth.mean(axis=0), float(turn)


def errors(estimate: np.ndarray, truth: np.ndarray, aligned: bool = False) -> dict:
    """Errors of a trajectory at the times it shares with the truth: root mean square, largest, at the end."""
    i = np.clip(np.searchsorted(truth[:, 0], estimate[:, 0]), 1, len(truth) - 1)
    # the true pose before or after, whichever is nearer in time
    i -= (estimate[:, 0] - truth[i - 1, 0]) < (truth[i, 0] - estimate[:, 0])
    near = np.abs(truth[i, 0] - estimate[:, 0]) <= MAX_DT
    e, t = estimate[near], truth[i[near]]
    if len(e) == 0:
        raise ValueError("the trajectories have no time in common")
    xy, turn = align(e[:, 1:3], t[:, 1:3]) if aligned else (e[:, 1:3], 0.0)
    off = np.hypot(*(xy - t[:, 1:3]).T)
    yaw = np.abs(np.remainder(e[:, 3] + turn - t[:, 3] + np.pi, 2.0 * np.pi) - np.pi)
    return {
        "poses": len(e),
        "rmse_m": float(np.sqrt(np.mean(off**2))),
        "max_m": float(off.max()),
        "end_m": float(off[-1]),
        "max_yaw_deg": float(np.degrees(yaw.max())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("truth", type=Path)
    parser.add_argument("trajectories", type=Path, nargs="+")
    parser.add_argument("--align", action="store_true", help="fit each trajectory to the truth first")
    args = parser.parse_args()
    truth = read_tum(args.truth)
    print(f"{'':32s} {'poses':>6s} {'rmse [m]':>9s} {'max [m]':>9s} {'end [m]':>9s} {'yaw max [deg]':>14s}")
    for path in args.trajectories:
        e = errors(read_tum(path), truth, args.align)
        numbers = f"{e['rmse_m']:9.3f} {e['max_m']:9.3f} {e['end_m']:9.3f} {e['max_yaw_deg']:14.2f}"
        print(f"{path.name[-32:]:32s} {e['poses']:6d} {numbers}")


if __name__ == "__main__":
    main()
