#!/usr/bin/env python3
"""Draw one exploration of a random floor: the robot's map at six moments, with the frontiers it chose between.

    python indoor/scripts/explore_demo.py --seed 1 --out explore_seed1.png

With ``--gain-weight`` above 0 the robot prefers long frontiers to near ones.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src")]

from indoor_sar.frontier import FREE, UNKNOWN, FrontierCfg, find_frontiers
from indoor_sar.standin import coverage, explore, make_floor

RESOLUTION = 0.1  # [m]
UNKNOWN_GREY, FREE_WHITE, WALL = "#c9c8c2", "#fcfcfb", "#2b2b29"
TRAIL, TARGET, OTHER = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_SOFT = "#0b0b0b", "#52514e"


def draw_map(ax, known: np.ndarray, trail: np.ndarray, title: str) -> None:
    """The map, the way driven so far and the robot at its end."""
    layer = np.where(known == UNKNOWN, 0, np.where(known == FREE, 1, 2))
    cmap = ListedColormap([UNKNOWN_GREY, FREE_WHITE, WALL])
    ax.imshow(layer, cmap=cmap, vmin=0, vmax=2, origin="lower", interpolation="nearest")
    ax.plot(trail[:, 1], trail[:, 0], color=TRAIL, lw=1.4, solid_capstyle="round")
    ax.scatter([trail[-1, 1]], [trail[-1, 0]], s=42, color=INK, edgecolors=FREE_WHITE, linewidths=1.5, zorder=5)
    ax.set_title(title, fontsize=10, color=INK_SOFT, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_choice(ax, target, path: np.ndarray, others: list) -> None:
    """The frontier the robot chose, the way to it, and the frontiers it did not choose."""
    for f in others:
        ax.scatter(f.cells[:, 1], f.cells[:, 0], s=5, color=OTHER, marker="s", linewidths=0)
    ax.scatter(target.cells[:, 1], target.cells[:, 0], s=5, color=TARGET, marker="s", linewidths=0)
    ax.plot(path[:, 1], path[:, 0], color=TARGET, lw=1.4, ls=(0, (3, 2)))
    ax.scatter([target.goal[1]], [target.goal[0]], s=70, color=TARGET, marker="*", edgecolors=FREE_WHITE, zorder=4)


def trail_index_per_decision(trail: np.ndarray, robots: list[tuple[int, int]]) -> list[int]:
    """Index into ``trail`` of the robot's cell at each decision."""
    out, i = [], 0
    for robot in robots:
        while tuple(int(v) for v in trail[i]) != robot:
            i += 1
        out.append(i)
    return out


def add_legend(fig) -> None:
    handles = [
        Patch(facecolor=UNKNOWN_GREY, label="not seen yet"),
        Patch(facecolor=FREE_WHITE, edgecolor=INK_SOFT, linewidth=0.5, label="seen: free"),
        Patch(facecolor=WALL, label="seen: wall or rubble"),
        Line2D([], [], color=TRAIL, lw=2, label="driven so far"),
        Line2D([], [], color=TARGET, lw=2, ls=(0, (3, 2)), label="chosen frontier, and the A* path to its goal (star)"),
        Line2D([], [], color=OTHER, lw=3, label="other frontiers"),
        Line2D([], [], color=INK, marker="o", ls="", markersize=6, label="robot"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False, fontsize=9, labelcolor=INK_SOFT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gain-weight", type=float, default=FrontierCfg.gain_weight)
    parser.add_argument("--out", type=Path, default=Path("explore.png"))
    args = parser.parse_args()

    cfg = FrontierCfg(gain_weight=args.gain_weight)
    occupied, start = make_floor(args.seed, resolution=RESOLUTION)
    decisions = []

    def record(known, robot, target, path) -> None:
        others = [f for f in find_frontiers(known, robot, RESOLUTION, cfg) if f.goal != target.goal]
        decisions.append((known.copy(), robot, target, path.copy(), others))

    run = explore(occupied, start, RESOLUTION, cfg, on_decision=record)
    score = coverage(occupied, run.known, start, RESOLUTION, cfg)

    # five decisions spread over the run, then the finished map
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor=FREE_WHITE, layout="constrained")
    picks = np.unique(np.linspace(0, len(decisions) - 1, 5).round().astype(int))
    steps_before = trail_index_per_decision(run.trail, [robot for _, robot, *_ in decisions])
    for ax, k in zip(axes.flat, picks, strict=False):
        known, _, target, path, others = decisions[k]
        trail = run.trail[: steps_before[k] + 1]
        driven = np.hypot(*np.diff(trail, axis=0).T).sum() * RESOLUTION
        frontiers = "1 frontier" if not others else f"{len(others) + 1} frontiers"
        draw_map(ax, known, trail, f"decision {k + 1} of {len(decisions)} · {driven:.0f} m driven · {frontiers}")
        draw_choice(ax, target, path, others)
    last = axes.flat[len(picks)]
    draw_map(last, run.known, run.trail, f"finished · {run.length_m:.0f} m driven · no frontier left")
    for ax in axes.flat[len(picks) + 1 :]:
        ax.axis("off")
    add_legend(fig)

    title = (
        f"Frontier exploration of stand-in floor {args.seed} (24 × 16 m, 0.1 m cells): "
        f"{score['coverage']:.1%} of the floor the robot can stand on is mapped, {score['wrong_cells']} wrong cells"
    )
    closed_off = int((~occupied).sum()) - int((run.known == FREE).sum())
    if closed_off > 50:
        title += f"; {closed_off * RESOLUTION**2:.0f} m² are closed off by rubble"
    fig.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left")
    fig.savefig(args.out, dpi=200)
    print(
        f"{args.out}: {run.decisions} decisions, {run.length_m:.1f} m, coverage {score['coverage']:.4f}, "
        f"{run.switches} changes of target"
    )


if __name__ == "__main__":
    main()
