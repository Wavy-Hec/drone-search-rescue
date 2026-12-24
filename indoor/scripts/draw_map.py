#!/usr/bin/env python3
"""Draw what the SLAM made of a log, next to what the odometry alone would draw.

    indoor/lidar_slam/build/run_log logs/intel.log --trajectory logs/intel.tum --map logs/intel.pgm
    python indoor/scripts/draw_map.py logs/intel.log logs/intel.tum logs/intel.pgm --out logs/intel.png

A log of the simulators has a truth: ``--truth floor_202.truth.tum`` draws where the robot really was as well, and
``--floor 202`` the real floor beside it. Needs matplotlib.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_trajectory import errors, read_tum

CELL = 0.05  # of the map run_log writes; its middle is the start of the drive [m]
INK, SOFT, FRAME, POINTS = "#191919", "#666666", "#d0d0d0", "#8a8a8a"
TRUE, THOUGHT = "#257de0", "#f47230"


def read_map(path: Path) -> np.ndarray:
    with open(path, "rb") as file:
        file.readline()
        width, height = map(int, file.readline().split())
        file.readline()
        return np.frombuffer(file.read(), np.uint8).reshape(height, width)


def walls(ranges: np.ndarray, head: list[float], poses: np.ndarray) -> np.ndarray:
    """Where the rays of the scans end when the robot stood at ``poses`` ``(N, 3)``."""
    first, step, low, high, x, y = head
    seen = (ranges >= low) & (ranges <= min(high, 12.0))
    angles = first + step * np.arange(ranges.shape[1])
    ax, ay = x + np.where(seen, ranges, 0) * np.cos(angles), y + np.where(seen, ranges, 0) * np.sin(angles)
    c, s = np.cos(poses[:, 2:]), np.sin(poses[:, 2:])
    return np.column_stack([(poses[:, :1] + c * ax - s * ay)[seen], (poses[:, 1:2] + s * ax + c * ay)[seen]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("map", type=Path)
    parser.add_argument("--truth", type=Path, help="where the robot really was (*.truth.tum)")
    parser.add_argument("--floor", type=int, help="also draw this floor of the simulators")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with open(args.log) as file:
        head = [float(v) for v in file.readline().split()]
        rows = np.loadtxt(file)
    slam, grid = read_tum(args.trajectory), read_map(args.map)
    truth = read_tum(args.truth) if args.truth else None
    titles = ["By its odometry alone", "With the SLAM"]
    if truth is not None:
        off = [errors(path, truth)["max_m"] for path in (rows[:, :4], slam)]
        titles = [f"{titles[0]}: up to {off[0]:.1f} m off", f"{titles[1]}: up to {100 * off[1]:.0f} cm off"]

    panels, size = (2, (13.0, 6.9)) if args.floor is None else (3, (16.5, 5.6))
    fig, axes = plt.subplots(1, panels, figsize=size, dpi=110 if panels == 3 else 140, layout="constrained")
    every = max(1, len(rows) // 2000)
    points = walls(rows[::every, 4:], head, rows[::every, 1:4])
    axes[0].plot(points[:, 0], points[:, 1], ",", color=POINTS, alpha=0.35, rasterized=True)
    (x, y), half = rows[0, 1:3], CELL * np.array(grid.shape[::-1]) / 2
    around = (x - half[0], x + half[0], y - half[1], y + half[1])
    axes[1].imshow(grid, cmap="gray", vmin=0, vmax=254, extent=around, interpolation="nearest")
    black = np.argwhere(np.flipud(grid) == 0)[:, ::-1] * CELL + [around[0], around[2]]
    for axis, path in ((axes[0], rows[:, 1:3]), (axes[1], slam[:, 1:3])):
        if truth is not None:
            axis.plot(truth[:, 1], truth[:, 2], color=TRUE, lw=3.2, label="where the robot really was")
        axis.plot(path[:, 0], path[:, 1], color=THOUGHT, lw=1.4, label="where it thought it was")
    low, high = np.percentile(black, 0.1, axis=0) - 1.7, np.percentile(black, 99.9, axis=0) + 1.7
    axes[1].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    if args.floor is not None:
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root), str(root.parent / "sim" / "src")]
        from indoor_sar.standin import make_floor

        floor = make_floor(args.floor)[0]
        extent = (0, 0.1 * floor.shape[1], 0, 0.1 * floor.shape[0])
        axes[2].imshow(~floor, cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent, interpolation="nearest")
        axes[2].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
        axes[0].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
        if truth is not None:
            axes[2].plot(truth[:, 1], truth[:, 2], color=TRUE, lw=2)
        titles.append("The real floor")
    for axis, title in zip(axes, titles, strict=True):
        axis.set_title(title, color=INK, fontsize=13, loc="left")
        axis.set_aspect("equal")
        axis.set_xlabel("metres", color=SOFT, fontsize=9)
        axis.tick_params(colors=SOFT, labelsize=9)
        axis.spines[:].set_color(FRAME)
    lines = axes[0].get_legend_handles_labels()
    fig.legend(*lines, loc="outside lower center", ncols=2, fontsize=11, frameon=False, labelcolor=INK)
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
