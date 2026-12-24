"""Turn camera captures with instance segmentation (Isaac Lab) into a YOLO detection dataset.

A capture is a folder with ``rgb_<k>.png|jpg|npy``, ``instance_<k>.png|npy`` (the instance id of every pixel) and
``instance_<k>.json`` for every frame ``<k>``, or with ``rgb/<k>.*`` and ``instance/<k>.*``. Captures in ``train/``,
``val/`` and ``test/`` become these splits. The JSON names the class of every id. It is the ``info`` dict of Isaac Lab's
``instance_id_segmentation_fast`` (not colorized) or ``{id: class}``, and may hold ``bboxUnclipped``: the full boxes
``{id: [x0, y0, x1, y1]}`` of the objects that the image border cuts, in inclusive pixels.
"""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .yolo_files import IMAGE_SUFFIXES, SPLITS, write_data_yaml

log = logging.getLogger("drone_gcs.dataset")

IGNORED_LABELS = {"", "background", "unlabelled", "unlabeled", "unknown", "none"}


@dataclass
class ConvertConfig:
    """What to label and how to split."""

    classes: list[str] | None = None  # in the order of the YOLO ids; None = all that occur, sorted
    min_area: int = 20  # smaller instances are dropped [visible px]
    min_side: int = 4  # ... and those with a narrower box [px]
    max_truncation: float = 1.0  # objects at the border with a larger share outside are dropped (1 = none)
    mask_dropped: bool = True  # paint the dropped ones over, so the detector does not learn them as background
    val_frac: float = 0.15
    split_mode: str = "block"  # "block": runs of frames go to val, as neighbours look nearly the same; or "random"
    block_size: int = 50  # longest run, shorter in a small capture
    seed: int = 0
    image_format: str = "copy"  # copy | png | jpg
    skip_empty: bool = False  # leave out frames without labels
    prim_rules: dict = field(default_factory=dict)  # part of a prim path -> class


@dataclass
class Box:
    """One instance and the tight box of its visible pixels (inclusive)."""

    cls: str
    inst: int
    x0: int
    y0: int
    x1: int
    y1: int
    area: int  # visible pixels

    @property
    def w(self) -> int:
        """Width [px]."""
        return self.x1 - self.x0 + 1

    @property
    def h(self) -> int:
        """Height [px]."""
        return self.y1 - self.y0 + 1


@dataclass
class Frame:
    """The files of one captured frame."""

    key: str
    rgb: Path
    seg: Path
    info: Path | None
    split: str | None = None  # its folder in a split capture


def _class_of(value: str | dict | None, prim_rules: dict[str, str]) -> str | None:
    """The class in one entry of the mapping: a name, "class:name", "name,other", {"class": name} or a prim path."""
    if isinstance(value, dict):
        value = value.get("class", value.get("semantic", value.get("label")))
    if value is None:
        return None
    name = str(value)
    if name.startswith("/"):
        return next((cls for part, cls in prim_rules.items() if part in name), None)
    name = name.split(",")[0].strip()
    return name.split(":", 1)[1] if ":" in name else name


def parse_id_mapping(info: dict, prim_rules: dict[str, str] | None = None) -> dict[int, str]:
    """``{instance id: class}`` from an annotator's ``info`` dict or a plain mapping."""
    classes = {}
    for key, value in info.get("idToSemantics", info.get("idToLabels", info)).items():
        name = _class_of(value, prim_rules or {})
        if str(key).isdecimal() and name is not None and name.lower() not in IGNORED_LABELS:
            classes[int(key)] = name
    return classes


def instance_boxes(
    seg: np.ndarray, id_to_class: dict[int, str], min_area: int = 1, min_side: int = 1
) -> tuple[list[Box], Counter]:
    """Boxes of the instances with a class in an id image (H, W), and how many were too small, by reason."""
    boxes = []
    dropped: Counter = Counter()
    ids, areas = np.unique(seg, return_counts=True)
    for i, area in zip(ids.tolist(), areas.tolist(), strict=True):
        if i not in id_to_class:
            continue
        mask = seg == i
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        box = Box(id_to_class[i], i, int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1]), area)
        if area < min_area:
            dropped["tiny_area"] += 1
        elif min(box.w, box.h) < min_side:
            dropped["tiny_side"] += 1
        else:
            boxes.append(box)
    return boxes, dropped


def touches_border(b: Box, width: int, height: int) -> tuple[bool, bool]:
    """Whether the box reaches the left or right border, and the top or bottom border."""
    return b.x0 <= 0 or b.x1 >= width - 1, b.y0 <= 0 or b.y1 >= height - 1


def visible_fraction(
    b: Box, width: int, height: int, class_size: tuple[float, float] | None, full_box: tuple | None
) -> float:
    """Share of an object that lies inside the image, estimated from its boxes.

    Compared with its ``full_box`` if that is known, else with the usual (w, h) of its class. Without either it counts
    as whole.
    """
    cut_x, cut_y = touches_border(b, width, height)
    if not (cut_x or cut_y):
        return 1.0
    if full_box is not None:
        x0, y0, x1, y1 = full_box
        return min(1.0, b.w * b.h / max(1.0, (x1 - x0 + 1) * (y1 - y0 + 1)))
    if class_size is None:
        return 1.0
    share_x = min(1.0, b.w / class_size[0]) if cut_x else 1.0
    share_y = min(1.0, b.h / class_size[1]) if cut_y else 1.0
    return float(share_x * share_y)


def yolo_line(cls_id: int, b: Box, width: int, height: int) -> str:
    """``class cx cy w h``, as shares of the image. The box ends at the right edge of its last pixel."""
    cx = (b.x0 + b.x1 + 1) / 2.0 / width
    cy = (b.y0 + b.y1 + 1) / 2.0 / height
    return f"{cls_id} {cx:.6f} {cy:.6f} {b.w / width:.6f} {b.h / height:.6f}"


def frame_annotations(
    seg: np.ndarray,
    id_to_class: dict[int, str],
    class_ids: dict[str, int],
    cfg: ConvertConfig,
    class_sizes: dict[str, tuple[float, float]] | None = None,
    full_boxes: dict[int, tuple] | None = None,
) -> tuple[list[str], Counter, list[int]]:
    """Label lines of one frame, the number of dropped instances by reason, and the ids of those to paint over:
    the dropped ones of the wanted classes. Objects of other classes are background."""
    height, width = seg.shape
    boxes, dropped = instance_boxes(seg, id_to_class, cfg.min_area, cfg.min_side)
    kept = {b.inst for b in boxes}
    paint = [i for i in np.unique(seg).tolist() if id_to_class.get(i) in class_ids and i not in kept]
    lines = []
    for b in boxes:
        if b.cls not in class_ids:
            dropped["unknown_class"] += 1
            continue
        visible = visible_fraction(b, width, height, (class_sizes or {}).get(b.cls), (full_boxes or {}).get(b.inst))
        if visible < 1.0 - cfg.max_truncation:
            dropped["truncated"] += 1
            paint.append(b.inst)
            continue
        lines.append(yolo_line(class_ids[b.cls], b, width, height))
    return lines, dropped, paint


def paint_over(img: np.ndarray, seg: np.ndarray, ids: list[int]) -> np.ndarray:
    """A copy of ``img`` with the pixels of the instances ``ids`` in the mean colour of the others."""
    mask = np.isin(seg, ids)
    others = img[~mask]
    out = img.copy()
    out[mask] = np.round(others.mean(axis=0)).astype(img.dtype) if others.size else 0
    return out


def find_frames(src: Path) -> list[Frame]:
    """The frames of one capture folder that have a picture and a segmentation."""
    in_folders = (src / "rgb").is_dir() and (src / "instance").is_dir()
    pictures = (src / "rgb").iterdir() if in_folders else src.glob("rgb_*")
    frames = []
    for rgb in sorted(p for p in pictures if p.suffix.lower() in (*IMAGE_SUFFIXES, ".npy")):
        key = rgb.stem if in_folders else rgb.stem.removeprefix("rgb_")
        base = src / "instance" / key if in_folders else src / f"instance_{key}"
        seg = next((p for p in (Path(f"{base}.npy"), Path(f"{base}.png")) if p.exists()), None)
        info = Path(f"{base}.json")
        if seg is not None:
            frames.append(Frame(key, rgb, seg, info if info.exists() else None))
    return frames


def find_split_frames(src: Path) -> list[Frame]:
    """The frames of a capture with ``train/``, ``val/`` or ``test/`` folders, none for another layout."""
    frames = []
    for split in SPLITS:
        if (src / split).is_dir():
            for frame in find_frames(src / split):
                frame.split = split
                frames.append(frame)
    return frames


def load_image(path: Path) -> np.ndarray:
    """An image file as it is stored: PNG and JPG in OpenCV's BGR, ``.npy`` as it was saved."""
    if path.suffix.lower() == ".npy":
        return np.load(path)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"cannot read {path}")
    return img


def load_seg(path: Path) -> np.ndarray:
    """Instance ids (H, W)."""
    seg = load_image(path)
    return (seg[..., 0] if seg.ndim == 3 else seg).astype(np.int64)


def effective_block_size(n_frames: int, cfg: ConvertConfig) -> int:
    """Frames per block. In a small capture the frames wanted for val are cut into equal blocks, as whole blocks of
    ``cfg.block_size`` would miss the wanted share by far."""
    n_val = round(cfg.val_frac * n_frames)
    longest = max(1, cfg.block_size)
    if n_val == 0:
        return longest
    return min(longest, math.ceil(n_val / math.ceil(n_val / longest)))


def split_keys(keys: list[str], cfg: ConvertConfig) -> dict[str, str]:
    """``{frame key: "train" | "val"}``, with at least one block in each when there are two or more."""
    rng = random.Random(cfg.seed)
    n_val = round(cfg.val_frac * len(keys))
    if cfg.split_mode == "random":
        order = list(range(len(keys)))
        rng.shuffle(order)
        val = {keys[i] for i in order[:n_val]}
        return {key: "val" if key in val else "train" for key in keys}

    size = effective_block_size(len(keys), cfg)
    blocks = [keys[i : i + size] for i in range(0, len(keys), size)]
    order = list(range(len(blocks)))
    rng.shuffle(order)
    if len(blocks) > 1 and len(blocks[-1]) < size:  # a short last block is only used to fill up
        order.remove(len(blocks) - 1)
        order.append(len(blocks) - 1)
    chosen: list[int] = []
    n = 0
    for i in order:
        if n >= n_val:
            break
        if n and n + len(blocks[i]) > n_val + size // 2:
            continue
        chosen.append(i)
        n += len(blocks[i])
    if cfg.val_frac > 0 and not chosen:
        chosen.append(order[0])
    if len(blocks) > 1 and len(chosen) == len(blocks):
        chosen.remove(order[-1])
    return {key: "val" if i in chosen else "train" for i, block in enumerate(blocks) for key in block}


def _frame_info(frame: Frame, common: dict[int, str], prim_rules: dict) -> tuple[dict[int, str], dict[int, tuple]]:
    """Class of every instance id and the full boxes of the cut-off instances. ``common`` holds for all frames."""
    info = json.loads(frame.info.read_text()) if frame.info is not None else {}
    full_boxes = {int(i): tuple(int(v) for v in box) for i, box in (info.get("bboxUnclipped") or {}).items()}
    return {**common, **parse_id_mapping(info, prim_rules)}, full_boxes


def _write_image(frame: Frame, seg: np.ndarray, paint: list[int], image_format: str, folder: Path) -> None:
    suffix = frame.rgb.suffix.lower()
    keep_format = image_format == "copy" and suffix != ".npy"
    if keep_format and not paint:
        shutil.copyfile(frame.rgb, folder / f"{frame.key}{suffix}")
        return
    img = load_image(frame.rgb)
    if suffix == ".npy":  # saved from Isaac Lab as RGB or RGBA
        img = np.ascontiguousarray(img[..., 2::-1])
    if paint:
        img = paint_over(img, seg, paint)
    if not keep_format:
        suffix = ".jpg" if image_format == "jpg" else ".png"
    quality = [] if suffix == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 95]
    cv2.imwrite(str(folder / f"{frame.key}{suffix}"), img, quality)


def _class_sizes(
    frames: list[Frame], common: dict[int, str], cfg: ConvertConfig
) -> tuple[list[str], dict[str, tuple[float, float]]]:
    """The classes that occur, sorted, and the median (w, h) [px] of the whole objects of each class."""
    seen = set()
    sizes = defaultdict(list)
    for frame in frames:
        seg = load_seg(frame.seg)
        height, width = seg.shape
        id_to_class, _ = _frame_info(frame, common, cfg.prim_rules)
        for b in instance_boxes(seg, id_to_class, cfg.min_area, cfg.min_side)[0]:
            seen.add(b.cls)
            if not any(touches_border(b, width, height)):
                sizes[b.cls].append((b.w, b.h))
    return sorted(seen), {name: tuple(np.median(np.array(v), axis=0)) for name, v in sizes.items()}


def _split_warnings(
    images: Counter, val_share: float, split_mode: str, block_size: int | None, cfg: ConvertConfig
) -> list[str]:
    warnings = []
    if block_size is not None and block_size < cfg.block_size:
        warnings.append(f"small capture: val blocks of {block_size} frames instead of {cfg.block_size}")
    if not images:
        return warnings
    if split_mode != "folders" and abs(val_share - cfg.val_frac) > 0.05:
        warnings.append(f"val share {val_share:.0%} differs from val_frac {cfg.val_frac:.0%}")
    if not images["train"]:
        warnings.append("no training images")
    if split_mode == "folders" and not images["val"]:
        warnings.append("no validation images")
    return warnings


def convert_dataset(src: str | Path, out: str | Path, cfg: ConvertConfig, mapping: dict | None = None) -> dict:
    """Write the YOLO dataset of a capture: images, labels, ``data.yaml`` and ``dataset_stats.json``. Returns what is
    in the last one. ``mapping`` is an ``info`` dict that holds for all frames."""
    src, out = Path(src), Path(out)
    frames = find_split_frames(src) or find_frames(src)
    if not frames:
        raise FileNotFoundError(f"no rgb_*/instance_* (or rgb/ + instance/, or train/ + val/) frames in {src}")
    common = parse_id_mapping(mapping or {}, cfg.prim_rules)
    classes, class_sizes = _class_sizes(frames, common, cfg)
    classes = cfg.classes or classes
    class_ids = {name: i for i, name in enumerate(classes)}

    split_mode, block_size = cfg.split_mode, None
    if frames[0].split is not None:
        split_mode = "folders"
    else:
        split_of = split_keys([frame.key for frame in frames], cfg)
        for frame in frames:
            frame.split = split_of[frame.key]
        if split_mode == "block":
            block_size = effective_block_size(len(frames), cfg)
    splits = [s for s in SPLITS if s != "test" or any(frame.split == "test" for frame in frames)]
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    images, boxes, dropped = Counter(), Counter(), Counter()
    per_class: dict[str, Counter] = defaultdict(Counter)
    n_painted = 0
    for frame in frames:
        seg = load_seg(frame.seg)
        id_to_class, full_boxes = _frame_info(frame, common, cfg.prim_rules)
        lines, reasons, paint = frame_annotations(seg, id_to_class, class_ids, cfg, class_sizes, full_boxes)
        dropped.update(reasons)
        if not lines and cfg.skip_empty:
            dropped["empty_frame"] += 1
            continue
        if not cfg.mask_dropped:
            paint = []
        _write_image(frame, seg, paint, cfg.image_format, out / "images" / frame.split)
        (out / "labels" / frame.split / f"{frame.key}.txt").write_text("".join(f"{line}\n" for line in lines))
        n_painted += len(paint)
        images[frame.split] += 1
        boxes[frame.split] += len(lines)
        for line in lines:
            per_class[frame.split][classes[int(line.split()[0])]] += 1
    write_data_yaml(out, "seg_to_yolo", {split: f"images/{split}" for split in splits}, dict(enumerate(classes)))

    val_share = images["val"] / images.total() if images else 0.0
    warnings = _split_warnings(images, val_share, split_mode, block_size, cfg)
    for warning in warnings:
        log.warning("seg_to_yolo: %s", warning)
    stats = {
        "source": str(src.resolve()),
        "out": str(out.resolve()),
        "classes": classes,
        "frames": len(frames),
        "images": images,
        "boxes": boxes,
        "per_class": per_class,
        "dropped": dropped,
        "painted_instances": n_painted,
        "split": {"mode": split_mode, "block_size": block_size, "val_share": round(val_share, 4)},
        "warnings": warnings,
        "class_median_size_px": {name: [round(float(v), 1) for v in size] for name, size in class_sizes.items()},
        "config": asdict(cfg),
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
