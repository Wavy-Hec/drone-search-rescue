#!/usr/bin/env python3
"""Write YOLO label files for the VisDrone detection set (http://aiskyeye.com, real drone photos, for research use).

The classes are numbered as in Ultralytics' VisDrone dataset: 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck,
6 tricycle, 7 awning-tricycle, 8 bus, 9 motor. Ultralytics hosts the validation set as VisDrone2019-DET-val.zip in the
releases of its assets repository.

    python scripts/visdrone_to_yolo.py --src ~/data/VisDrone2019-DET-val --out ~/data/VisDrone2019-DET-val/labels
    python scripts/eval_external.py --images ~/data/VisDrone2019-DET-val/images \\
        --labels ~/data/VisDrone2019-DET-val/labels --person-ids 0,1 --weights ../downloads/drone_sar_yolo26n.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.yolo_files import list_images  # noqa: E402


def convert_line(line: str, width: int, height: int) -> str | None:
    """The YOLO label of an annotation ``left,top,width,height,score,category,truncation,occlusion`` [px], or None for
    an ignored region (score 0)."""
    fields = line.strip().split(",")
    if len(fields) < 6 or fields[4] == "0":
        return None
    left, top, w, h = (float(v) for v in fields[:4])
    cls = int(fields[5]) - 1
    cx, cy = (left + w / 2) / width, (top + h / 2) / height
    return f"{cls} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}"


def convert(src: Path, out: Path) -> tuple[int, int]:
    """Write a label file for every image of ``src/images``. Returns the number of images and of labels."""
    out.mkdir(parents=True, exist_ok=True)
    images = list_images(src / "images")
    n_labels = 0
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            raise OSError(f"cannot read {path}")
        height, width = img.shape[:2]
        annotations = src / "annotations" / f"{path.stem}.txt"
        lines = annotations.read_text().splitlines() if annotations.is_file() else []
        labels = [label for label in (convert_line(line, width, height) for line in lines) if label is not None]
        (out / f"{path.stem}.txt").write_text("".join(f"{label}\n" for label in labels))
        n_labels += len(labels)
    return len(images), n_labels


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, metavar="DIR", help="VisDrone folder with images/ and annotations/")
    p.add_argument("--out", required=True, metavar="DIR", help="folder for the YOLO label files")
    a = p.parse_args(argv)
    src = Path(a.src).expanduser()
    if not (src / "images").is_dir() or not (src / "annotations").is_dir():
        p.error(f"--src: {src} needs images/ and annotations/ folders")
    n_images, n_labels = convert(src, Path(a.out).expanduser())
    print(f"{n_images} images, {n_labels} labels -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
