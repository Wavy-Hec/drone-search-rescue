#!/usr/bin/env python3
"""Turn the recording of a real robot into a log for the SLAM (``run_log`` and ``play_log``).

    python indoor/scripts/convert_recording.py logs/intel.script.gz logs/intel.log

It reads the two text formats of the Radish data sets: CARMEN logs (lines ``FLASER``) and the older one of the Intel
Research Lab (lines ``POS`` and ``LASER-RANGE``). Two files to try:

* Dieter Fox, intel_lab, http://hdl.handle.net/1721.1/62287 (``intel.script.gz``)
* Cyrill Stachniss, mit-csail-3rd-floor, http://hdl.handle.net/1721.1/62274

The laser is taken to look 180 degrees ahead from the middle of the robot. The log starts at 0, 0, 0.
"""

from __future__ import annotations

import argparse
import gzip
import math
from pathlib import Path

import numpy as np

NO_ECHO = 81.0  # these lasers write about 81.9 m for a ray that met nothing [m]
# The older format has the times at which the lines arrived: in bursts, and one in ten is written wrongly. Only their
# order is right. There is an odometry line every 0.1 s, and a scan stands 0.35 s later in the file than it was taken:
# with that, the turns of the odometry fit the turns that the laser sees.
ODOMETRY_STEP, SCAN_DELAY = 0.1, 0.35  # [s]


def read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The odometry ``(N, 4)`` as t, x, y, yaw, the times of the scans ``(M,)``, and their ranges ``(M, rays)`` [m]."""
    odometry, times, ranges = [], [], []
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", errors="replace") as file:
        for line in file:
            words = line.replace(":", " ").split()
            if not words:
                continue
            if words[0] == "FLASER":  # rays, ranges, corrected pose, odometry, time
                rays = int(words[1])
                x, y, yaw, t = map(float, words[5 + rays : 9 + rays])
                odometry.append((t, x, y, yaw))
                times.append(t)
                ranges.append([float(r) for r in words[2 : 2 + rays]])
            elif words[0] == "POS" and len(words) == 6:  # seconds, microseconds, x, y [cm], heading [degrees]
                x, y, heading = map(float, words[3:])
                odometry.append((ODOMETRY_STEP * len(odometry), x / 100, y / 100, math.radians(heading)))
            elif words[0] == "LASER-RANGE":  # seconds, microseconds, laser, rays, opening angle, ranges [cm]
                times.append(ODOMETRY_STEP * len(odometry) - SCAN_DELAY)
                ranges.append([float(r) / 100 for r in words[6 : 6 + int(words[4])]])
    if not times:
        raise SystemExit(f"{path}: no line FLASER or LASER-RANGE in it")
    return np.array(odometry), np.array(times), np.array(ranges)


def odometry_at(times: np.ndarray, odometry: np.ndarray) -> np.ndarray:
    """The odometry at the times of the scans ``(M, 3)``, seen from the first of them."""
    t, first = np.unique(odometry[:, 0], return_index=True)
    x, y, yaw = odometry[first, 1:].T
    poses = np.column_stack([np.interp(times, t, v) for v in (x, y, np.unwrap(yaw))])
    c, s = math.cos(poses[0, 2]), math.sin(poses[0, 2])
    poses -= poses[0]
    return np.column_stack([c * poses[:, 0] + s * poses[:, 1], c * poses[:, 1] - s * poses[:, 0], poses[:, 2]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()

    odometry, times, ranges = read(args.recording)
    keep = (times >= odometry[:, 0].min()) & (times <= odometry[:, 0].max()) & np.r_[True, np.diff(times) > 0]
    times, ranges = times[keep], ranges[keep]
    poses = odometry_at(times, odometry)
    rays = ranges.shape[1]
    step = math.pi / (rays - rays % 2)  # 361 rays every half degree include both ends, 180 every degree do not
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "w") as log:
        log.write(f"{-math.pi / 2:.9f} {step:.9f} 0.1 {NO_ECHO} 0 0\n")
        for t, (x, y, yaw), scan in zip(times - times[0], poses, ranges, strict=True):
            log.write(f"{t:.3f} {x:.6f} {y:.6f} {math.remainder(yaw, 2 * math.pi):.6f} ")
            log.write(" ".join("inf" if r >= NO_ECHO else f"{r:.3f}" for r in scan) + "\n")
    lasted, driven = times[-1] - times[0], np.hypot(*np.diff(poses[:, :2], axis=0).T).sum()
    print(f"{args.log}: {len(times)} scans of {rays} rays, {lasted:.0f} s, {driven:.0f} m by the odometry")


if __name__ == "__main__":
    main()
