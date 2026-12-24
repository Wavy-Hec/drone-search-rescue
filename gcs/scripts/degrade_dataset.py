#!/usr/bin/env python3
"""Write corrupted copies of one split of a YOLO dataset, as harder tests for the detector.

Every preset of drone_gcs/corruptions.py becomes a dataset of its own in OUT/<preset>/.

    python scripts/degrade_dataset.py --data ../datasets/drone_sar_yolo_v2/yolo/data.yaml --split val \\
        --out runs/degraded_val --presets dark,occlude30,altitude2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.corruptions import PRESETS, Preset, shrink_mosaic  # noqa: E402
from drone_gcs.yolo_files import Label, list_images, read_data_yaml, read_labels, write_data_yaml  # noqa: E402

Frame = tuple[str, np.ndarray, list[Label]]  # file stem, RGB image, labels


def read_split(root: Path, image_dir: str) -> list[Frame]:
    """The frames of a split, sorted by file name."""
    labels = read_labels(root, image_dir)
    frames = []
    for path in list_images(root / image_dir):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise OSError(f"cannot read {path}")
        frames.append((path.stem, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), labels.get(path.stem, [])))
    return frames


def corrupt(frames: list[Frame], preset: Preset, rng: np.random.Generator) -> list[Frame]:
    """The frames of the copy. A preset that tiles ``k * k`` frames leaves out the last ones that fill no tile."""
    if preset.frame is not None:
        return [(stem, preset.frame(rgb, labels, rng), labels) for stem, rgb, labels in frames]
    n = preset.k * preset.k
    tiled = []
    for start in range(0, len(frames) - n + 1, n):
        stems, images, labels = zip(*frames[start : start + n], strict=True)
        tiled.append((f"{stems[0]}_to_{stems[-1]}", *shrink_mosaic(images, labels, preset.k)))
    return tiled


def write_split(folder: Path, split: str, frames: list[Frame]) -> None:
    """The frames as PNG images and label files under ``folder``."""
    for sub in ("images", "labels"):
        (folder / sub / split).mkdir(parents=True)
    for stem, rgb, labels in frames:
        cv2.imwrite(str(folder / "images" / split / f"{stem}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels]
        (folder / "labels" / split / f"{stem}.txt").write_text("".join(lines))


def degrade(data: Path, split: str, out: Path, presets: list[str], seed: int = 0) -> dict[str, dict]:
    """Write a copy of ``split`` per preset. Returns the number of frames, labels and left-out source frames of each.

    An existing copy is refused, as its old frames would be scored together with the new ones.
    """
    root, splits, names = read_data_yaml(data)
    if split not in splits:
        raise ValueError(f"{data} has no split {split!r} (it has {', '.join(splits) or 'none'})")
    for name in presets:
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists already: choose another output folder")
    frames = read_split(root, splits[split])
    # Ultralytics refuses a data.yaml without train and val, so all three names point at this split.
    copy_splits = {key: f"images/{split}" for key in ("train", "val", split)}
    stats = {}
    for name in presets:
        preset = PRESETS[name]
        copy = corrupt(frames, preset, np.random.default_rng(seed))  # the same noise, whatever else is written
        write_split(out / name, split, copy)
        about = f"degrade_dataset: {name} ({preset.about}), from {split} of {data}"
        write_data_yaml(out / name, about, copy_splits, names)
        stats[name] = {
            "frames": len(copy),
            "labels": sum(len(labels) for _, _, labels in copy),
            "dropped_frames": len(frames) - len(copy) * preset.k * preset.k,
        }
    return stats


def parse_presets(text: str | None) -> list[str]:
    """``"dark,blur"`` -> ``["dark", "blur"]``, and every preset for None or an empty text."""
    names = [s.strip() for s in text.split(",") if s.strip()] if text else list(PRESETS)
    unknown = [s for s in names if s not in PRESETS]
    if unknown or not names:
        raise ValueError(f"unknown preset {', '.join(unknown) or '(none given)'}; presets: {', '.join(PRESETS)}")
    return names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="data.yaml from scripts/seg_to_yolo.py")
    p.add_argument("--split", default="val", help="the split to copy (default val)")
    p.add_argument("--out", required=True, metavar="DIR", help="one folder per preset is written in here")
    p.add_argument("--presets", default=None, help=f"comma-separated, default all: {','.join(PRESETS)}")
    p.add_argument("--seed", type=int, default=0, help="seed of the random corruptions (default 0)")
    a = p.parse_args(argv)
    try:
        presets = parse_presets(a.presets)
        stats = degrade(Path(a.data).expanduser().resolve(), a.split, Path(a.out).expanduser(), presets, a.seed)
    except (ValueError, FileExistsError) as e:
        p.error(str(e))
    for name, s in stats.items():
        line = f"{name}: {s['frames']} frames, {s['labels']} labels -> {Path(a.out) / name / 'data.yaml'}"
        if s["dropped_frames"]:
            line += f" ({s['dropped_frames']} last frames left out: too few for one more tiled frame)"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
