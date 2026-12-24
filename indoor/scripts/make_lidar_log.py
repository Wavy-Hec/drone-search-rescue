#!/usr/bin/env python3
"""Record a drive in the 2-D simulator, to test the SLAM without Isaac Lab.

    python indoor/scripts/make_lidar_log.py --seed 100 --out logs

The robot explores a random damaged floor. Then it drives the same way again with limited speed and turn rate, a noisy
laser and an odometry that drifts. A real laser turns on while the robot drives; here every scan is taken in one moment.
Writes ``floor_100.log`` and ``floor_100.truth.tum``, see ``indoor_sar/lidar_log.py``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src")]

from drone_lab.teaming.localization import integrate_pose, wrap_angle
from indoor_sar.lidar_log import DriveLog
from indoor_sar.standin import cast, exploration_path, make_floor

RESOLUTION = 0.1  # of the floor plan [m]
DT = 0.1  # one scan every 0.1 s
SPEED, TURN_RATE = 0.5, 1.0  # [m/s], [rad/s]
SENSOR = (0.12, 0.0)  # the laser sits a little ahead of the middle of the robot [m]


def drive(path: np.ndarray) -> np.ndarray:
    """True poses ``(N, 3)`` of a robot that follows ``path`` ``(M, 2)`` [m], one every :data:`DT`.

    It steers for a point a third of a metre ahead, and turns on the spot when that is behind it.
    """
    first = path[min(5, len(path) - 1)] - path[0]
    pose = np.array([*path[0], math.atan2(first[1], first[0])])
    poses, at = [pose], 0
    while at < len(path) - 1:
        while at < len(path) - 1 and np.hypot(*(path[at] - pose[:2])) < 0.35:
            at += 1
        way = path[at] - pose[:2]
        off = wrap_angle(math.atan2(way[1], way[0]) - pose[2])
        turn = float(np.clip(3.0 * off, -TURN_RATE, TURN_RATE))
        pose = integrate_pose(pose, SPEED * max(0.0, math.cos(off)) ** 2, 0.0, turn, DT)
        poses.append(pose)
    return np.array(poses)


def record(log: DriveLog, occupied: np.ndarray, truth: np.ndarray) -> None:
    """Take a scan at each of the poses ``truth``."""
    for i, pose in enumerate(truth):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        laser = pose[:2] + [c * SENSOR[0] - s * SENSOR[1], s * SENSOR[0] + c * SENSOR[1]]
        log.add(i * DT, pose, cast(occupied, RESOLUTION, laser, log.angles + pose[2], log.range_max))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seed", type=int, required=True, help="the floor, and the noise on it")
    parser.add_argument("--out", type=Path, required=True, help="folder for the two files")
    parser.add_argument("--range-noise", type=float, default=0.015, help="of the laser, standard deviation [m]")
    parser.add_argument("--range-noise-share", type=float, default=0.0, help="and this share of the range on top")
    parser.add_argument("--drift", type=float, default=1.0, help="scale of the odometry's drift; 0: none")
    args = parser.parse_args()

    occupied, start = make_floor(args.seed, resolution=RESOLUTION)
    truth = drive(exploration_path(occupied, start, RESOLUTION))
    if occupied[tuple((truth[:, 1::-1] / RESOLUTION).astype(int).T)].any():
        sys.exit("the robot drove through a wall: the log would be nonsense")

    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"floor_{args.seed}"
    with DriveLog(
        name,
        sensor=SENSOR,
        range_noise=args.range_noise,
        range_noise_share=args.range_noise_share,
        drift=args.drift,
        seed=args.seed,
    ) as log:
        record(log, occupied, truth)
    length = float(np.hypot(*np.diff(truth[:, :2], axis=0).T).sum())
    drift = float(np.hypot(*(log.odometry[:2] - truth[-1, :2])))
    print(f"{name}.log: {len(truth)} scans, {length:.0f} m driven, odometry {drift:.2f} m off at the end")


if __name__ == "__main__":
    main()
