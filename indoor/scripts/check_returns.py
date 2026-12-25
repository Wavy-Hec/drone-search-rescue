#!/usr/bin/env python3
"""How well does a map fit together where the robot came back to a place? For recordings without a ground truth.

    python indoor/scripts/check_returns.py logs/intel.log logs/intel.tum

It takes pairs of scans from the same place, at least a minute apart, lays the later one directly on the earlier one,
and compares that with where the trajectory puts it. The difference is how far apart the SLAM has drawn the same walls.

Pairs that see too little in common are left out, and so are pairs that could slide along each other, as in a bare
corridor. Errors of more than about a metre can be missed: the search starts where the trajectory puts the scan.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from evaluate_trajectory import read_tum

NEAR, TURNED = 1.0, 0.6  # two scans are from the same place when the robot stood this close [m] and turned [rad]
FITS = 0.08  # a point lies on the other scan when it is this close to it [m]
OVERLAP = 0.75  # and the scans fit when this share of the points of each does
FIRM = 0.1  # how well walls fix the position in the weaker direction: 0 in a bare corridor, 0.5 in a square room


def move(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + pose[:2]


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose ``b`` seen from pose ``a``."""
    return np.append(move(np.array([0.0, 0.0, -a[2]]), b[:2] - a[:2]), wrap(b[2] - a[2]))


def wrap(angle):
    return np.remainder(angle + np.pi, 2 * np.pi) - np.pi


def points_of(ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The hits of a scan, in the robot's frame."""
    seen = np.isfinite(ranges) & (ranges < 15.0)
    return ranges[seen, None] * np.column_stack([np.cos(angles[seen]), np.sin(angles[seen])])


class Walls:
    """A scan to lay another one on: its points, and the wall around each of them."""

    def __init__(self, points: np.ndarray):
        self.points, self.tree = points, cKDTree(points)
        near = points[self.tree.query(points, k=6)[1]]
        near = near - near.mean(axis=1, keepdims=True)
        spread, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
        self.normal = axes[:, :, 0]
        self.straight = spread[:, 0] < 0.1 * spread[:, 1]

    def fit(self, scan: np.ndarray, pose: np.ndarray) -> np.ndarray | None:
        """Point-to-line ICP from ``pose`` on. None when it does not settle, or could slide along the walls."""
        for i in range(40):
            points = move(pose, scan)
            distance, at = self.tree.query(points)
            use = (distance < max(0.12, 0.8 * 0.85**i)) & self.straight[at]  # closer and closer pairs only
            if use.sum() < 25:
                return None
            n, p = self.normal[at[use]], points[use]
            arm = p - pose[:2]
            jacobian = np.column_stack([n, n[:, 1] * arm[:, 0] - n[:, 0] * arm[:, 1]])
            gap = ((p - self.points[at[use]]) * n).sum(axis=1)
            step = np.linalg.lstsq(jacobian, -gap, rcond=None)[0]
            pose = pose + step
            if np.abs(step).max() < 1e-5:
                return pose if np.linalg.eigvalsh(n.T @ n / len(n))[0] >= FIRM else None
        return None

    def overlap(self, points: np.ndarray) -> float:
        """The share of the points of each scan that lie on the other one, whichever is smaller."""
        return min((self.tree.query(points)[0] < FITS).mean(), (cKDTree(points).query(self.points)[0] < FITS).mean())


def lay_on(later: np.ndarray, earlier: np.ndarray, guess: np.ndarray) -> np.ndarray | None:
    """The pose of the ``later`` scan on the ``earlier`` one: the best fit from nine places around the guess."""
    walls = Walls(earlier)
    best, best_overlap = None, OVERLAP
    for dx, dy in itertools.product((-0.3, 0.0, 0.3), repeat=2):
        pose = walls.fit(later, guess + [dx, dy, 0.0])
        if pose is None:
            continue
        overlap = walls.overlap(move(pose, later))
        if overlap > best_overlap:
            best, best_overlap = pose, overlap
    return best


def returns(
    ranges: np.ndarray, angles: np.ndarray, trajectory: np.ndarray, *, apart: float = 60.0, pairs: int = 300
) -> np.ndarray:
    """Try up to ``pairs`` returns and give a row ``(N, 4)`` for each that could be checked.

    The times of the later and the earlier scan [s], how far apart the trajectory puts the walls they both see [m], and
    at which angle [rad].
    """
    rng = np.random.default_rng(0)
    t, poses = trajectory[:, 0], trajectory[:, 1:4]
    tree, out = cKDTree(poses[:, :2]), []
    tried = 0
    for later in rng.permutation(len(t)):
        around = np.array(tree.query_ball_point(poses[later, :2], NEAR))
        around = around[(t[later] - t[around] > apart) & (np.abs(wrap(poses[later, 2] - poses[around, 2])) < TURNED)]
        if len(around) == 0:
            continue
        if tried == pairs:
            break
        tried += 1
        earlier = rng.choice(around)
        a, b = points_of(ranges[earlier], angles), points_of(ranges[later], angles)
        if min(len(a), len(b)) < 80:
            continue
        expected = between(poses[earlier], poses[later])
        found = lay_on(b, a, expected)
        if found is not None:
            gaps = np.linalg.norm(move(expected, b) - move(found, b), axis=1)
            out.append((t[later], t[earlier], np.median(gaps), abs(wrap(expected[2] - found[2]))))
    return np.array(out).reshape(-1, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("trajectory", type=Path, help="what run_log --trajectory wrote")
    parser.add_argument("--pairs", type=int, default=300, help="returns to try")
    args = parser.parse_args()
    with open(args.log) as file:
        first, step, *_, time_step = map(float, file.readline().split())
        rows = np.loadtxt(file)
    if time_step > 0:
        rows = rows[:-1]  # run_log leaves out the last scan of a laser that turns
    trajectory = read_tum(args.trajectory)
    if len(rows) != len(trajectory):
        parser.error(f"{len(rows)} scans, but {len(trajectory)} poses")
    found = returns(rows[:, 4:], first + step * np.arange(rows.shape[1] - 4), trajectory, pairs=args.pairs)
    if len(found) == 0:
        raise SystemExit("no return could be checked")
    off, turn = 100 * found[:, 2], np.degrees(found[:, 3])
    print(f"{len(found)} returns checked: walls {np.median(off):.1f} cm apart (median), nine in ten below", end=" ")
    print(f"{np.percentile(off, 90):.0f} cm, {off.max():.0f} cm at most; turned by up to {turn.max():.1f} degrees")
    for later, earlier, distance, angle in found[np.argsort(-found[:, 2])][:5]:
        print(f"  at {later:5.0f} s, back where it was at {earlier:5.0f} s: ", end="")
        print(f"{100 * distance:3.0f} cm, {np.degrees(angle):.1f} degrees")


if __name__ == "__main__":
    main()
