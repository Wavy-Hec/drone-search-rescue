#!/usr/bin/env python3
"""Score a fine-tuned detector on its dataset, next to the COCO model and, if wanted, an earlier fine-tuned one.

The precision, recall and mAP come from the Ultralytics validator. The objects found, missed and invented are counted
with the ground station's own detector, as the validator pads the frames to another size and merges boxes at another
IoU. Results and figures go next to the weights.

    python scripts/eval_detector.py --data ../datasets/drone_sar_yolo_v2/yolo/data.yaml \\
        --weights models/drone_sar_yolo26n.pt --previous models/drone_sar_yolo26n_tpose_v1.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np

if TYPE_CHECKING:
    from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.detector import COCO_WEIGHTS, Detector, YoloDetector  # noqa: E402
from drone_gcs.yolo_files import Label, list_images, pixel_box, read_data_yaml, read_labels  # noqa: E402

PERSON = 0  # class id, in COCO too
MATCH_IOU = 0.45  # a detection finds a label above this IoU, as in the validator's confusion matrix


class Dataset(NamedTuple):
    """A data.yaml and what it says."""

    yaml: Path
    root: Path
    image_dirs: dict[str, str]  # split -> image folder
    names: dict[int, str]


def validate(detector: YoloDetector, data: Dataset, split: str, a: argparse.Namespace, run: str, **kw) -> DetMetrics:
    """Run the Ultralytics validator. Its plots go to the folder ``run`` in ``--project``."""
    return detector.model.val(
        data=str(data.yaml),
        split=split,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=str(Path(a.project).expanduser().resolve()),
        name=run,
        exist_ok=True,
        verbose=False,
        **kw,
    )


def scores(metrics: DetMetrics, names: dict[int, str]) -> tuple[dict, dict]:
    """Precision, recall, mAP50 and mAP50-95 over all classes, and per class."""
    box = metrics.box
    keys = ("precision", "recall", "map50", "map50_95")
    overall = [box.mp, box.mr, box.map50, box.map]
    per_class = {
        names[int(c)]: {
            key: round(float(v), 4) for key, v in zip(keys, (box.p[i], box.r[i], box.ap50[i], box.ap[i]), strict=True)
        }
        for i, c in enumerate(metrics.ap_class_index)
    }
    return {key: round(float(v), 4) for key, v in zip(keys, overall, strict=True)}, per_class


def station_matrix(
    detector: Detector,
    root: Path,
    image_dir: str,
    names: dict[int, str],
    keep: list[int] | None = None,
    people: dict[Path, tuple[int, int]] | None = None,
) -> ConfusionMatrix:
    """Confusion matrix of the ground station's detector on one split, matched as the validator does: one to one, the
    most confident first.

    ``keep`` are the class ids to score (None: all). ``people`` is filled with the people (found, labelled) per image.
    """
    import torch
    from ultralytics.utils.metrics import ConfusionMatrix

    keep = sorted(names) if keep is None else keep
    ids = {names[c]: c for c in keep}
    labels = read_labels(root, image_dir)
    matrix = ConfusionMatrix(names=names)
    for path in list_images(root / image_dir):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise OSError(f"cannot read {path}")
        height, width = bgr.shape[:2]
        found = [d for d in detector.detect(bgr[..., ::-1]) if d.cls in ids]
        truth = [label for label in labels.get(path.stem, []) if label[0] in keep]
        detections = {
            "bboxes": torch.tensor([d.box for d in found], dtype=torch.float32).reshape(-1, 4),
            "conf": torch.tensor([d.conf for d in found], dtype=torch.float32),
            "cls": torch.tensor([ids[d.cls] for d in found], dtype=torch.float32),
        }
        boxes = [pixel_box(label, width, height) for label in truth]
        batch = {
            "bboxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "cls": torch.tensor([label[0] for label in truth], dtype=torch.float32),
        }
        found_before = matrix.matrix[PERSON, PERSON]
        matrix.process_batch(detections, batch, conf=0.0, iou_thres=MATCH_IOU)  # the detector has its own threshold
        if people is not None:
            n_found = int(matrix.matrix[PERSON, PERSON] - found_before)
            people[path] = (n_found, sum(label[0] == PERSON for label in truth))
    return matrix


def counts(matrix: np.ndarray, names: dict[int, str], classes: list[int] | None = None) -> dict:
    """Objects found, missed and invented per class, from a confusion matrix (rows: predicted, columns: true)."""
    out = {}
    for c in classes if classes is not None else sorted(names):
        found = int(matrix[c, c])
        out[names[c]] = {
            "found": found,
            "missed": int(matrix[:, c].sum()) - found,
            "false_alarms": int(matrix[c].sum()) - found,
        }
    return out


def draw_detections(detector: YoloDetector, path: Path, title: str) -> np.ndarray:
    """One frame with the detector's boxes, under a title bar."""
    result = detector.model.predict(
        str(path),
        conf=detector.conf,
        iou=detector.iou,
        imgsz=detector.imgsz,
        device=detector.device,
        classes=detector.class_ids,
        verbose=False,
    )[0]
    image = result.plot(line_width=2, font_size=11)
    n = len(result.boxes)
    header = np.full((28, image.shape[1], 3), 24, np.uint8)
    text = f"{title}: {n} detection{'s' if n != 1 else ''}"
    cv2.putText(header, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([header, image])


def side_by_side(columns: list[tuple[YoloDetector, str]], images: list[Path], out: Path) -> None:
    """A picture with a row per frame and a column per (detector, title)."""
    rows = []
    for path in images:
        parts = []
        for i, (detector, title) in enumerate(columns):
            part = draw_detections(detector, path, title if i else f"{title} ({path.stem})")
            parts += [np.full((part.shape[0], 6, 3), 255, np.uint8), part]
        row = np.hstack(parts[1:])
        rows += [np.full((6, row.shape[1], 3), 255, np.uint8), row]
    cv2.imwrite(str(out), np.vstack(rows[1:]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def pick_frames(root: Path, image_dir: str, n: int) -> list[Path]:
    """Up to ``n`` frames spread over the split: of each stretch the fullest one with a person in full view."""

    def person_in_view(label: Label) -> bool:
        c, cx, cy, w, h = label
        return c == PERSON and min(cx - w / 2, cy - h / 2) > 0.01 and max(cx + w / 2, cy + h / 2) < 0.99

    labels = read_labels(root, image_dir)
    candidates = [k for k, frame_labels in labels.items() if any(person_in_view(b) for b in frame_labels)]
    picks = [max(chunk, key=lambda k: len(labels[k])) for chunk in np.array_split(candidates, n) if len(chunk)]
    return [next((root / image_dir).glob(f"{k}.*")) for k in picks]


class ModelScores(NamedTuple):
    """How a model does on one split."""

    table: dict  # validator scores over all and per class, and the station's counts
    person: dict  # the same for the people alone
    people: dict[Path, tuple[int, int]]  # image -> people found, labelled
    matrix: ConfusionMatrix  # of the station's detector
    plots: Path  # folder of the validator's plots


def score_model(detector: YoloDetector, data: Dataset, split: str, a: argparse.Namespace, run: str) -> ModelScores:
    metrics = validate(detector, data, split, a, run)
    overall, per_class = scores(metrics, data.names)
    person, _ = scores(validate(detector, data, split, a, f"{run}_person", classes=[PERSON]), data.names)
    people: dict[Path, tuple[int, int]] = {}
    matrix = station_matrix(detector, data.root, data.image_dirs[split], data.names, people=people)
    at_conf = counts(matrix.matrix, data.names)
    table = {"all": overall, "per_class": per_class, "at_conf": at_conf}
    return ModelScores(table, {**person, **at_conf["person"]}, people, matrix, Path(metrics.save_dir))


def score_coco(detector: YoloDetector, data: Dataset, split: str, a: argparse.Namespace) -> dict:
    """The COCO model's scores for the people, the only class it shares with the dataset."""
    person, _ = scores(validate(detector, data, split, a, f"coco_{split}_person", classes=[PERSON]), data.names)
    matrix = station_matrix(detector, data.root, data.image_dirs[split], data.names, keep=[PERSON])
    return {**person, **counts(matrix.matrix, data.names, [PERSON])["person"]}


def save_plots(result: ModelScores, station_dir: Path, name: str, split: str, out_dir: Path) -> None:
    """Copy the precision-recall curve and the station's confusion matrix to the results."""
    station_dir.mkdir(parents=True, exist_ok=True)
    result.matrix.plot(normalize=False, save_dir=station_dir)
    plots = {"pr_curve": result.plots / "BoxPR_curve", "confusion_matrix": station_dir / "confusion_matrix"}
    for plot, source in plots.items():
        for suffix in (".png", ".svg"):  # depends on the version of Ultralytics
            if source.with_suffix(suffix).exists():
                shutil.copy2(source.with_suffix(suffix), out_dir / f"{name}_{plot}_{split}{suffix}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data.yaml from scripts/seg_to_yolo.py")
    p.add_argument("--weights", required=True, help="fine-tuned weights")
    p.add_argument("--coco", default=str(COCO_WEIGHTS), help="COCO weights, compared on the people only")
    p.add_argument("--previous", default=None, help="an earlier fine-tuned model to score on the same frames")
    p.add_argument("--splits", default="val,test", help="splits to score (those missing from data.yaml are skipped)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu", help="'cpu' or a GPU index such as '0'")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold of the ground station")
    p.add_argument("--samples", type=int, default=3, help="test frames in the side-by-side figure")
    p.add_argument("--out-dir", default=None, help="where the results go (default: next to the weights)")
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "eval"), help="Ultralytics validation folders")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    weights, yaml = Path(a.weights).expanduser().resolve(), Path(a.data).expanduser().resolve()
    name = weights.stem
    out_dir = Path(a.out_dir).expanduser() if a.out_dir else weights.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    data = Dataset(yaml, *read_data_yaml(yaml))
    station = {"device": a.device, "conf": a.conf, "imgsz": a.imgsz}
    fine = YoloDetector(weights, **station)
    coco = YoloDetector(a.coco, classes="person", **station)
    previous = YoloDetector(a.previous, **station) if a.previous else None

    splits = {}
    lost: dict[Path, int] = {}  # frames where only the new model finds everybody -> people the previous one misses
    for split in [s.strip() for s in a.splits.split(",") if s.strip() in data.image_dirs]:
        start = time.time()
        labels = read_labels(data.root, data.image_dirs[split])
        result = score_model(fine, data, split, a, f"{name}_{split}")
        person = {"fine_tuned": result.person, "coco": score_coco(coco, data, split, a)}
        entry = {
            "images": len(labels),
            "instances": Counter(data.names[label[0]] for frame in labels.values() for label in frame),
            **result.table,
            "person": person,
        }
        if previous is not None:
            before = score_model(previous, data, split, a, f"{Path(previous.weights).stem}_{split}")
            entry["previous"] = before.table
            person["previous"] = before.person
            for image, (found, labelled) in result.people.items():
                if found == labelled and before.people[image][0] < found:
                    lost[image] = found - before.people[image][0]
        entry["seconds"] = round(time.time() - start, 1)
        splits[split] = entry
        save_plots(result, Path(a.project).expanduser() / f"{name}_{split}_station", name, split, out_dir)
        totals: Counter = Counter()
        for class_counts in entry["at_conf"].values():
            totals.update(class_counts)
        line = f"{split}: all {entry['all']}; at conf {a.conf}: {dict(totals)}; "
        line += f"person fine-tuned {person['fine_tuned']} vs COCO {person['coco']}"
        if previous is not None:
            line += f" vs previous {person['previous']}"
        print(line, flush=True)

    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "weights": str(weights),
        "coco_weights": coco.weights,
        "previous_weights": previous.weights if previous is not None else None,
        "data": str(data.yaml),
        "imgsz": a.imgsz,
        "conf": a.conf,
        "station_detector": fine.describe(),
        "match_iou": MATCH_IOU,
        "splits": splits,
    }
    figure_split = "test" if "test" in data.image_dirs else "val"
    frames = pick_frames(data.root, data.image_dirs[figure_split], a.samples)
    if frames:
        side_by_side([(fine, "fine-tuned"), (coco, "stock COCO, person")], frames, out_dir / f"{name}_vs_coco.jpg")
        report["figure"] = {"split": figure_split, "frames": [f.stem for f in frames], "conf": a.conf}
    if lost:  # of each stretch the frame where the previous model misses the most people
        chunks = np.array_split(np.array(sorted(lost), dtype=object), min(a.samples, len(lost)))
        frames = [max(chunk, key=lost.__getitem__) for chunk in chunks]
        columns = [(fine, "fine-tuned"), (previous, Path(previous.weights).stem)]
        side_by_side(columns, frames, out_dir / f"{name}_vs_previous.jpg")
        report["figure_previous"] = {"frames": [f.stem for f in frames], "people_missed": [lost[f] for f in frames]}
    path = out_dir / f"{name}_eval.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"results -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
