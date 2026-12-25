#!/usr/bin/env python3
"""Draw the plan of a random damaged floor, for the simulated robot of ``explorer/``.

    python indoor/scripts/make_floor.py --seed 200 --out logs/floor_200.pgm

A grey image, one pixel for every 10 cm, walls and rubble are black. The robot starts at x = 1.25 m, y = 1.25 m.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indoor_sar.standin import make_floor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", type=float, nargs=2, default=(24.0, 16.0), metavar=("X", "Y"), help="[m]")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    occupied, _ = make_floor(args.seed, tuple(args.size), resolution=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.where(occupied[::-1], 0, 254).astype(np.uint8)  # an image begins at the top
    args.out.write_bytes(b"P5\n%d %d\n255\n" % pixels.shape[::-1] + pixels.tobytes())


if __name__ == "__main__":
    main()
