#!/usr/bin/env python3
"""Score the ground station's detector on one split and on corrupted copies of it.

It finds nearly everything in the simulator's clean frames, which leaves nothing to compare. The copies are those of
scripts/degrade_dataset.py, the counts those of scripts/eval_detector.py. Both go to ``--out``.

    python scripts/eval_robustness.py --data ../datasets/drone_sar_yolo_v2/yolo/data.yaml \\
        --weights models/drone_sar_yolo26n.pt --split val --presets dark,blur,occlude30,altitude2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")]

from degrade_dataset import degrade, parse_presets  # noqa: E402
from drone_gcs.corruptions import PRESETS  # noqa: E402
from drone_gcs.detector import Detector, YoloDetector  # noqa: E402
from drone_gcs.yolo_files import list_images, read_data_yaml  # noqa: E402
from eval_detector import MATCH_IOU, PERSON, counts, station_matrix  # noqa: E402

CLEAN = "clean"  # the row of the split as it is
COLUMNS = (  # of robustness.csv
    "preset",
    "frames",
    "people_found",
    "people_labelled",
    "people_false_alarms",
    "found",
    "labelled",
    "false_alarms",
)


def score(detector: Detector, datasets: dict[str, Path], split: str) -> list[dict]:
    """The detector's counts on ``split`` of every ``{name: data.yaml}``: a row with :data:`COLUMNS` and, under
    ``per_class``, the counts of each class."""
    rows = []
    for name, data in datasets.items():
        root, image_dirs, names = read_data_yaml(data)
        per_class = counts(station_matrix(detector, root, image_dirs[split], names).matrix, names)
        person = per_class[names[PERSON]]
        rows.append(
            {
                "preset": name,
                "frames": len(list_images(root / image_dirs[split])),
                "people_found": person["found"],
                "people_labelled": person["found"] + person["missed"],
                "people_false_alarms": person["false_alarms"],
                "found": sum(c["found"] for c in per_class.values()),
                "labelled": sum(c["found"] + c["missed"] for c in per_class.values()),
                "false_alarms": sum(c["false_alarms"] for c in per_class.values()),
                "per_class": per_class,
            }
        )
    return rows


def markdown(rows: list[dict], setup: str) -> str:
    """The rows as a table, under the line ``setup`` about the model and the data."""
    head = [
        "Preset",
        "Corruption",
        "Frames",
        "People found / labelled",
        "People false alarms",
        "All found / labelled",
        "All false alarms",
    ]
    lines = ["# Detector robustness", "", setup, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        about = "none: the split as it is" if r["preset"] == CLEAN else PRESETS[r["preset"]].about
        cells = [r["preset"], about, r["frames"], f"{r['people_found']} / {r['people_labelled']}"]
        cells += [r["people_false_alarms"], f"{r['found']} / {r['labelled']}", r["false_alarms"]]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data.yaml from scripts/seg_to_yolo.py")
    p.add_argument("--weights", required=True, help="detector weights")
    p.add_argument("--split", default="val", help="the split to score and corrupt (default val)")
    p.add_argument("--presets", default=None, help=f"comma-separated, default all: {','.join(PRESETS)}")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold of the ground station")
    p.add_argument("--device", default="cpu", help="'cpu' or a GPU such as 'cuda:0'")
    p.add_argument("--out", default=None, metavar="DIR", help="output folder (default: runs/<time>_robustness)")
    a = p.parse_args(argv)

    data, weights = Path(a.data).expanduser().resolve(), Path(a.weights).expanduser().resolve()
    default_out = PROJECT_ROOT / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_robustness"
    out = Path(a.out).expanduser() if a.out else default_out
    try:
        presets = parse_presets(a.presets)
        copies = degrade(data, a.split, out, presets)
    except (ValueError, FileExistsError) as e:
        p.error(str(e))
    detector = YoloDetector(weights, device=a.device, conf=a.conf)
    datasets = {CLEAN: data, **{name: out / name / "data.yaml" for name in presets}}
    rows = score(detector, datasets, a.split)
    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "weights": str(weights),
        "data": str(data),
        "split": a.split,
        "station_detector": detector.describe(),
        "match_iou": MATCH_IOU,
        "frames_left_out": {name: s["dropped_frames"] for name, s in copies.items() if s["dropped_frames"]},
        "rows": rows,
    }
    (out / "robustness.json").write_text(json.dumps(report, indent=2))
    with open(out / "robustness.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    text = markdown(rows, f"{weights.name} ({detector.describe()}) on the {a.split} split of {data}.")
    (out / "robustness.md").write_text(text)
    print(text)
    print(f"wrote {out}/robustness.md, robustness.csv and robustness.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
