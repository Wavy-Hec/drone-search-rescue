#!/usr/bin/env python3
"""Look for people in the pictures of another program: pictures come in on stdin, and boxes go out on stdout.

    python scripts/find_people.py --size 848 480 < pictures.rgb

A picture is WIDTH x HEIGHT x 3 bytes, RGB, from the top left. The answer to each is a line of JSON,
``[[x1, y1, x2, y2, score], ...]`` in pixels. This is a program of its own for the robot in ``indoor/``: Ultralytics is
AGPL-3.0 and that code is not, and its packages do not get along with those of Isaac Lab.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.detector import COCO_WEIGHTS, YoloDetector


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, nargs=2, default=(848, 480), metavar=("WIDTH", "HEIGHT"), help="of a picture")
    p.add_argument(
        "--weights",
        type=Path,
        default=COCO_WEIGHTS,
        help="default: the stock YOLO26n, because the fine-tuned model only knows people from above",
    )
    p.add_argument("--device", default="auto", help="cpu, cuda:0 or auto (default: cuda:0 if at least 2 GiB are free)")
    a = p.parse_args()
    width, height = a.size

    # Only the answers may go to stdout. Everything else that is printed there, also by C++ code, goes to stderr.
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    detector = YoloDetector(
        a.weights,
        device=a.device,
        conf=0.15,  # low, because the robot puts many looks together
        imgsz=32 * math.ceil(max(a.size) / 32),  # YOLO takes multiples of 32
        classes="person",
    )
    print(detector.describe(), flush=True)  # above all, whether it runs on the GPU
    size = 3 * width * height  # of a picture [bytes]
    while len(raw := sys.stdin.buffer.read(size)) == size:
        people = detector.detect(np.frombuffer(raw, np.uint8).reshape(height, width, 3))
        print(json.dumps([[*person.box, person.conf] for person in people]), file=answers, flush=True)


if __name__ == "__main__":
    main()
