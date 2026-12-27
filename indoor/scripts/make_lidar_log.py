#!/usr/bin/env python3
"""Record a simulated drive through a random damaged floor, to test the SLAM without Isaac Lab.

    python indoor/scripts/make_lidar_log.py --seed 100 --out logs

The way is that of a simple exploration on a perfect map (``indoor_sar/frontier.py``). The robot drives it with limited
speed and turn rate, a noisy laser and an odometry that drifts. A real laser needs 0.1 to 0.2 s for one turn, and the
robot drives on while it turns. That is what ``--turning`` does, with 0.1 s; without it every scan is taken in one
moment. ``--turning backwards`` is a laser that measures the last ray of the list first, as the driver ``rplidar_ros``
writes its scans. Writes ``floor_100.log`` and ``floor_100.truth.tum``, see ``indoor_sar/lidar_log.py``.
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
DT = 0.1  # from scan to scan, and what a turning laser needs for one turn [s]
SPEED, TURN_RATE = 0.5, 1.0  # [m/s], [rad/s]
RAYS = 360  # of one scan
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


def record(log: DriveLog, occupied: np.ndarray, truth: np.ndarray, backwards: bool = False) -> None:
    """Take a scan at each of the poses ``truth``. While a turning laser takes one, the robot drives on to the next."""
    share = np.arange(len(log.angles)) * log.time_step / DT  # of the way to the next pose, when each ray is measured
    if backwards:
        share = share[::-1]
    for i, pose in enumerate(truth):
        step = truth[min(i + 1, len(truth) - 1)] - pose
        step[2] = wrap_angle(step[2])
        x, y, yaw = pose[:, None] + step[:, None] * share  # in a straight line: the arc is less than 1 mm beside it
        c, s = np.cos(yaw), np.sin(yaw)
        laser = np.stack([x + c * SENSOR[0] - s * SENSOR[1], y + s * SENSOR[0] + c * SENSOR[1]])
        log.add(i * DT, pose, cast(occupied, RESOLUTION, laser, log.angles + yaw, log.range_max))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seed", type=int, required=True, help="the floor, and the noise on it")
    parser.add_argument("--out", type=Path, required=True, help="folder for the two files")
    parser.add_argument("--range-noise", type=float, default=0.015, help="of the laser, standard deviation [m]")
    parser.add_argument("--range-noise-share", type=float, default=0.0, help="and this share of the range on top")
    parser.add_argument("--drift", type=float, default=1.0, help="scale of the odometry's drift; 0: none")
    parser.add_argument(
        "--turning",
        nargs="?",
        const="forwards",
        choices=("forwards", "backwards"),
        help="the laser turns while the robot drives, and measures the first ray of the list first, or the last one",
    )
    args = parser.parse_args()

    occupied, start = make_floor(args.seed, resolution=RESOLUTION)
    truth = drive(exploration_path(occupied, start, RESOLUTION))
    if occupied[tuple((truth[:, 1::-1] / RESOLUTION).astype(int).T)].any():
        sys.exit("the robot drove through a wall: the log would be nonsense")

    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"floor_{args.seed}"
    with DriveLog(
        name,
        RAYS,
        sensor=SENSOR,
        time_step=DT / RAYS if args.turning else 0.0,
        range_noise=args.range_noise,
        range_noise_share=args.range_noise_share,
        drift=args.drift,
        seed=args.seed,
    ) as log:
        record(log, occupied, truth, args.turning == "backwards")
    length = float(np.hypot(*np.diff(truth[:, :2], axis=0).T).sum())
    drift = float(np.hypot(*(log.odometry[:2] - truth[-1, :2])))
    print(f"{name}.log: {len(truth)} scans, {length:.0f} m driven, odometry {drift:.2f} m off at the end")


if __name__ == "__main__":
    main()
