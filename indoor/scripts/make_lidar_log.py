#!/usr/bin/env python3
"""Record what a robot's laser and odometry would give on a stand-in floor, to test the SLAM without a simulator.

The robot explores a random damaged floor (``indoor_sar.standin``), then this script drives the same route again as
a real robot would: with a limited speed and turn rate, a noisy 360-degree laser and an odometry that drifts (the
drift model of the rescue robot, ``drone_lab.teaming.localization``). One thing is kinder than a real laser: every
scan is taken in one moment, not while the robot drives on.

    python indoor/scripts/make_lidar_log.py --seed 100 --out logs

writes ``floor_100.log``, what the robot measured, and ``floor_100.truth.tum``, where it really was. The format is
described in ``indoor_sar/lidar_log.py``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src")]

from drone_lab.teaming.localization import integrate_pose, wrap_angle  # noqa: E402
from indoor_sar.lidar_log import DriveLog  # noqa: E402
from indoor_sar.standin import exploration_path, make_floor  # noqa: E402

RESOLUTION = 0.1  # of the floor plan [m]
DT = 0.1  # one scan every 0.1 s
SPEED, TURN_RATE = 0.5, 1.0  # [m/s], [rad/s]
SENSOR = (0.12, 0.0)  # the laser sits a little ahead of the middle of the robot [m]


def cast(occupied: np.ndarray, resolution: float, xy: np.ndarray, angles: np.ndarray, max_range: float) -> np.ndarray:
    """Exact distance along each ray to the first occupied cell [m]; ``inf`` beyond ``max_range``.

    Every ray walks from cell border to cell border (Amanatides and Woo, 1987), all rays in step.
    """
    ny, nx = occupied.shape
    direction = np.stack([np.cos(angles), np.sin(angles)])
    direction[np.abs(direction) < 1e-12] = 1e-12
    start = np.asarray(xy, dtype=float)[:, None] / resolution
    cell = np.repeat(np.floor(start).astype(int), len(angles), axis=1)
    step = np.sign(direction).astype(int)
    border = (cell + (step > 0) - start) / direction  # distance to the next border in x and in y, in cells
    per_cell = 1.0 / np.abs(direction)
    out = np.full(len(angles), np.inf)
    active = np.arange(len(angles))
    while len(active):
        axis = np.argmin(border[:, active], axis=0)
        distance = border[axis, active]
        cell[axis, active] += step[axis, active]
        border[axis, active] += per_cell[axis, active]
        ix, iy = cell[0, active], cell[1, active]
        inside = (distance * resolution <= max_range) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        hit = inside.copy()
        hit[inside] = occupied[iy[inside], ix[inside]]
        out[active[hit]] = distance[hit] * resolution
        active = active[inside & ~hit]
    return out


def drive(path: np.ndarray) -> np.ndarray:
    """True poses ``(N, 3)`` every :data:`DT` of a robot that follows ``path`` ``(M, 2)`` [m]: it steers for a point
    a third of a metre ahead, and turns on the spot when that is behind it."""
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
