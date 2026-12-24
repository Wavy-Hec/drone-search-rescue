#!/usr/bin/env python3
"""Fine-tune YOLO on simulator images (a dataset of scripts/seg_to_yolo.py).

The best weights go to ``--out``, with their scores and training curves next to them. The settings are made for about
2000 images on a 16 GB GPU.

    python scripts/train_detector.py --data ../datasets/drone_yolo/data.yaml --dry-run
    python scripts/train_detector.py --data ../datasets/drone_yolo/data.yaml --epochs 120
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.detector import COCO_WEIGHTS  # noqa: E402
from drone_gcs.yolo_files import list_images, read_data_yaml, read_labels  # noqa: E402


def count_split(root: Path, image_dir: str) -> tuple[int, int]:
    """Number of images and of labelled boxes."""
    folder = root / image_dir
    n_images = len(list_images(folder)) if folder.is_dir() else 0
    return n_images, sum(len(labels) for labels in read_labels(root, image_dir).values())


def train_settings(a: argparse.Namespace) -> dict:
    """The arguments of Ultralytics' ``train``."""
    return {
        "data": str(Path(a.data).expanduser().resolve()),
        "epochs": a.epochs,
        "patience": a.patience,
        "imgsz": a.imgsz,
        "batch": a.batch,
        "device": a.device,
        "workers": a.workers,
        "cache": a.cache if a.cache != "none" else False,
        "project": str(Path(a.project).expanduser().resolve()),
        "name": a.name,
        "exist_ok": False,
        "seed": a.seed,
        "deterministic": True,
        "cos_lr": True,
        "close_mosaic": 15,
        "flipud": 0.5,  # seen from above, nothing has a right way up
        "fliplr": 0.5,
        "mosaic": 1.0,
        "scale": 0.5,
        "degrees": 0.0,
        "pretrained": True,
        "plots": True,
        "verbose": True,
    }


def train(a: argparse.Namespace, names: dict[int, str], report: dict) -> None:
    """Train, copy the best weights to ``--out`` and write their scores and curves next to them."""
    if a.offline:
        os.environ["YOLO_OFFLINE"] = "1"
    from ultralytics import YOLO  # noqa: PLC0415

    start = time.time()
    model = YOLO(str(Path(a.model).expanduser()))
    results = model.train(**report["train_args"])
    trainer = model.trainer
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trainer.best, out)
    for suffix in ("png", "csv"):
        curves = Path(trainer.save_dir) / f"results.{suffix}"
        if curves.exists():
            shutil.copy2(curves, out.with_name(f"{out.stem}_training.{suffix}"))
    box = results.box
    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "weights": str(out),
        "source_best": str(trainer.best),
        "start_model": a.model,
        "train_minutes": round((time.time() - start) / 60, 1),
        "epochs_run": trainer.epoch + 1,
        "metrics": {k: float(v) for k, v in results.results_dict.items()},
        "per_class": {
            names[int(c)]: {"ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i])}
            for i, c in enumerate(results.ap_class_index)
        },
        **report,
    }
    metrics_path = out.with_name(f"{out.stem}_metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2))
    print(f"best weights -> {out}\nmetrics -> {metrics_path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data.yaml from scripts/seg_to_yolo.py")
    p.add_argument("--model", default=str(COCO_WEIGHTS), help="starting weights (default: COCO yolo26n.pt)")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=30, help="stop after this many epochs without a better val score")
    p.add_argument("--imgsz", type=int, default=640, help="960 for objects smaller than about 15 px")
    p.add_argument("--batch", type=int, default=32, help="32 images take 5-6 GB on the GPU at 640 px")
    p.add_argument("--device", default="0", help="'0' (first GPU) or 'cpu'")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", choices=("ram", "disk", "none"), default="ram", help="2000 images take 1.8 GB of RAM")
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "train"), help="Ultralytics project dir")
    p.add_argument("--name", default=f"detector_{time.strftime('%Y%m%d_%H%M%S')}")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(PROJECT_ROOT / "models" / "detector.pt"), help="where the best weights go")
    p.add_argument("--offline", action="store_true", help="set YOLO_OFFLINE=1 (no update checks or analytics)")
    p.add_argument("--dry-run", action="store_true", help="check the dataset, print the training config and stop")
    a = p.parse_args(argv)

    data = Path(a.data).expanduser()
    if not data.exists():
        print(f"error: {data} not found", file=sys.stderr)
        return 2
    root, splits, names = read_data_yaml(data)
    n_train, b_train = count_split(root, splits.get("train", "images/train"))
    n_val, b_val = count_split(root, splits.get("val", "images/val"))
    problems = []
    if not names:
        problems.append("data.yaml has no class names")
    if n_train == 0:
        problems.append("no training images")
    if n_val == 0:
        problems.append("no validation images")
    if not Path(a.model).expanduser().exists():
        problems.append(f"model weights {a.model} not found")
    report = {
        "dataset": {
            "yaml": str(data.resolve()),
            "classes": names,
            "train_images": n_train,
            "train_boxes": b_train,
            "val_images": n_val,
            "val_boxes": b_val,
        },
        "model": a.model,
        "train_args": train_settings(a),
        "output": a.out,
        "problems": problems,
    }
    print(json.dumps(report, indent=2))
    if a.dry_run:
        return 1 if problems else 0
    if problems:
        print("refusing to train: " + "; ".join(problems), file=sys.stderr)
        return 2
    train(a, names, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
