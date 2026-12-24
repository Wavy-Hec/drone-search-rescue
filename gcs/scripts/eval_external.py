#!/usr/bin/env python3
"""Score the detector on real aerial images with YOLO labels, for the people only.

People should be about as large as in the mission camera, which has 1.54 cm of ground per pixel. So ``--scale`` is the
ground resolution of the images in cm per pixel, divided by 1.54.

    python scripts/eval_external.py --images ~/data/aerial/images/val --labels ~/data/aerial/labels/val \\
        --person-ids 0,1 --weights models/drone_sar_yolo26n.pt --scale 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.detector import Detector, YoloDetector  # noqa: E402
from drone_gcs.external_eval import MISSION_TILE, PERSON, evaluate_people, read_yolo_labels  # noqa: E402
from drone_gcs.yolo_files import list_images  # noqa: E402


def yolo_detector(a: argparse.Namespace) -> YoloDetector:
    """The ground station's detector, for people only."""
    return YoloDetector(Path(a.weights).expanduser(), device=a.device, conf=a.conf, classes=PERSON)


def load_items(images: list[Path], labels_dir: Path, person_ids: set[int]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """RGB image and pixel boxes (N, 4) of the people for every image, read one at a time."""
    for k, path in enumerate(images, 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise OSError(f"cannot read {path}")
        height, width = bgr.shape[:2]
        boxes = read_yolo_labels(labels_dir / f"{path.stem}.txt", width, height, person_ids)
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), boxes
        if k % 50 == 0:
            print(f"[{k}/{len(images)}] images", flush=True)


def markdown(report: dict) -> str:
    """The report as Markdown."""

    def ratio(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    if report["tile"] is None:
        cut = "given whole to the detector"
    else:
        cut = f"cut into {report['tile'][0]} x {report['tile'][1]} px tiles that overlap by {report['overlap']}"
    counts = [report[key] for key in ("images", "people_labelled", "found", "missed", "false_alarms")]
    lines = [
        "# People on external images",
        "",
        f"Images: {report['images_dir']}. Labels: {report['labels_dir']}, class ids "
        f"{', '.join(map(str, report['person_ids']))}. Detector: {report['detector']}.",
        f"Every image is resized by {report['scale']}, then {cut}. A label is found when a person box overlaps "
        f"it with an IoU of at least {report['match_iou']}.",
        "",
        "| Images | People labelled | Found | Missed | False alarms | Precision | Recall |",
        "|---|---|---|---|---|---|---|",
        f"| {' | '.join(map(str, counts))} | {ratio(report['precision'])} | {ratio(report['recall'])} |",
        "",
        "| Longer side of the label [px] | People labelled | Found | Recall |",
        "|---|---|---|---|",
    ]
    for name, size in report["by_size"].items():
        lines.append(f"| {name} | {size['labelled']} | {size['found']} | {ratio(size['recall'])} |")
    lines += ["", "The size of a label is measured in the resized image."]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, metavar="DIR", help="folder of the images (.png, .jpg, .jpeg)")
    p.add_argument("--labels", required=True, metavar="DIR", help="folder of the YOLO label files (<image stem>.txt)")
    p.add_argument("--person-ids", required=True, metavar="IDS", help="class ids of the people in the labels, e.g. 0,1")
    p.add_argument("--weights", required=True, help="detector weights, e.g. models/drone_sar_yolo26n.pt")
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="resize every image by this factor first: its cm of ground per pixel / 1.54 (default 1)",
    )
    p.add_argument("--no-tile", action="store_true", help="give the whole image to the detector, which resizes it")
    p.add_argument("--overlap", type=float, default=0.2, help="share of a tile that neighbours overlap (default 0.2)")
    p.add_argument("--iou", type=float, default=0.45, help="a box finds a label at this IoU or more (default 0.45)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold of the detector (default 0.25)")
    p.add_argument("--device", default="cpu", help="'cpu' or a GPU index such as '0'")
    p.add_argument("--limit", type=int, default=None, metavar="N", help="only the first N images, by file name")
    p.add_argument("--out", default=None, metavar="DIR", help="output folder (default: runs/<time>_external_eval)")
    a = p.parse_args(argv)
    a.images, a.labels = Path(a.images).expanduser(), Path(a.labels).expanduser()
    for flag, folder in (("--images", a.images), ("--labels", a.labels)):
        if not folder.is_dir():
            p.error(f"{flag}: no such folder: {folder}")
    try:
        a.person_ids = {int(s) for s in a.person_ids.split(",") if s.strip()}
    except ValueError:
        p.error("--person-ids must be whole numbers, e.g. 0,1")
    if not a.person_ids:
        p.error("--person-ids needs at least one class id")
    if a.scale <= 0:
        p.error("--scale must be above 0")
    if not 0 <= a.overlap < 1:
        p.error("--overlap must be at least 0 and below 1")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be at least 1")
    images = list_images(a.images)[: a.limit]
    if not images:
        p.error(f"--images: no image in {a.images}")
    if not any((a.labels / f"{path.stem}.txt").is_file() for path in images):  # most likely the wrong folder
        p.error(f"--labels: no label file in {a.labels} has the name of an image")
    return a


def main(argv: list[str] | None = None, make_detector: Callable[[argparse.Namespace], Detector] = yolo_detector) -> int:
    """``make_detector`` builds the detector from the options. The tests pass their own."""
    a = parse_args(argv)
    detector = make_detector(a)
    tile = None if a.no_tile else MISSION_TILE
    items = load_items(list_images(a.images)[: a.limit], a.labels, a.person_ids)
    result = evaluate_people(detector, items, a.scale, tile, a.overlap, a.iou)
    report = {
        "created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "images_dir": str(a.images),
        "labels_dir": str(a.labels),
        "person_ids": sorted(a.person_ids),
        "weights": a.weights,
        "detector": detector.describe(),
        "conf": a.conf,
        "scale": a.scale,
        "tile": None if tile is None else list(tile),
        "overlap": None if tile is None else a.overlap,
        "match_iou": a.iou,
        **result,
    }
    default_out = PROJECT_ROOT / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_external_eval"
    out_dir = Path(a.out).expanduser() if a.out else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "external_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    text = markdown(report)
    (out_dir / "external_eval.md").write_text(text)
    print(text)
    print(f"wrote {out_dir}/external_eval.md and external_eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
