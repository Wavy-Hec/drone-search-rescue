"""Score a detector on labelled real aerial images, for the people only.

Boxes are (x1, y1, x2, y2) in continuous pixel coordinates, as in :mod:`drone_gcs.detector`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from pathlib import Path

import cv2
import numpy as np

from .detector import Detection, Detector
from .yolo_files import pixel_box, read_label_file

PERSON = "person"
MISSION_TILE = (640, 480)  # (w, h) [px] of the mission camera's picture
MERGE_IOS = 0.5  # boxes of two tiles are one object when this share of the smaller one lies in the larger one
SIZE_EDGES = (16, 32, 64, 128)  # of the longer side of a label [px]
SIZE_BUCKETS = ("<16", "16-32", "32-64", "64-128", ">=128")


def read_yolo_labels(path: Path, width: int, height: int, keep_ids: Collection[int]) -> np.ndarray:
    """Pixel boxes (N, 4) of the labels with a class in ``keep_ids``. Without a label file there are none."""
    labels = read_label_file(path) if path.is_file() else []
    boxes = [pixel_box(label, width, height) for label in labels if label[0] in keep_ids]
    return np.array(boxes, float).reshape(-1, 4)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union (N, M) of the boxes ``a`` (N, 4) and ``b`` (M, 4), 0 for boxes without area."""
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0.0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0.0, None)
    inter = w * h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def box_ios(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection of two boxes over the area of the smaller one: 1 when one lies inside the other."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(w, 0.0) * max(h, 0.0) / smaller if smaller > 0 else 0.0


def _tile_starts(size: int, tile: int, overlap: float) -> list[int]:
    if size <= tile:
        return [0]
    step = max(1, round(tile * (1.0 - overlap)))
    return [*range(0, size - tile, step), size - tile]


def tile_origins(
    width: int, height: int, tile: tuple[int, int] = MISSION_TILE, overlap: float = 0.2
) -> list[tuple[int, int]]:
    """Top-left corners (x, y) of the tiles (w, h) that cover an image, row by row.

    Neighbours share the fraction ``overlap`` of a tile. The last tile of a row or column ends at the image border, so
    it shares more.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be at least 0 and below 1, got {overlap}")
    columns = _tile_starts(width, tile[0], overlap)
    return [(x, y) for y in _tile_starts(height, tile[1], overlap) for x in columns]


def merge_tiles(found: list[tuple[int, Detection]], ios: float = MERGE_IOS) -> list[Detection]:
    """Every object once, from (tile index, detection) pairs with boxes in pixels of the whole image.

    The most confident detections come first. A later one of the same class that overlaps an object enough is taken as
    another view of it, and the object's box grows to hold both, so a person cut by the border of a tile comes out
    whole. Two detections of the same tile stay apart, because the detector has told them apart already.
    """
    kept: list[tuple[set[int], Detection]] = []  # the tiles an object was seen in, and the object
    for tile, det in sorted(found, key=lambda pair: pair[1].conf, reverse=True):
        for k, (tiles, ob) in enumerate(kept):
            if ob.cls == det.cls and tile not in tiles and box_ios(ob.box, det.box) >= ios:
                (x1, y1, x2, y2), (u1, v1, u2, v2) = ob.box, det.box
                union = (min(x1, u1), min(y1, v1), max(x2, u2), max(y2, v2))
                kept[k] = (tiles | {tile}, Detection(ob.cls_id, ob.cls, ob.conf, union))
                break
        else:
            kept.append(({tile}, det))
    return [ob for _, ob in kept]


def detect_tiled(
    detector: Detector, rgb: np.ndarray, tile: tuple[int, int] = MISSION_TILE, overlap: float = 0.2
) -> list[Detection]:
    """Detections in an RGB image of any size, from overlapping tiles of (w, h) px."""
    height, width = rgb.shape[:2]
    found = []
    for k, (x, y) in enumerate(tile_origins(width, height, tile, overlap)):
        for d in detector.detect(rgb[y : y + tile[1], x : x + tile[0]]):
            x1, y1, x2, y2 = d.box
            found.append((k, Detection(d.cls_id, d.cls, d.conf, (x1 + x, y1 + y, x2 + x, y2 + y))))
    return merge_tiles(found)


def match_boxes(
    det_boxes: np.ndarray, det_conf: np.ndarray, gt_boxes: np.ndarray, iou: float = 0.45
) -> tuple[np.ndarray, np.ndarray]:
    """Match detections to labels one to one: from the most confident on, each takes the free label it overlaps most,
    if their IoU is at least ``iou``.

    Returns the index of its detection for every label (-1: missed), and for every detection if it is a false alarm.
    """
    overlaps = box_iou(det_boxes, gt_boxes)
    matched = np.full(len(gt_boxes), -1, int)
    for d in np.argsort(-det_conf, kind="stable"):
        free = np.where(matched < 0, overlaps[d], -1.0)
        if free.size and free.max() >= iou:
            matched[free.argmax()] = d
    false_alarm = np.ones(len(det_boxes), bool)
    false_alarm[matched[matched >= 0]] = False
    return matched, false_alarm


def size_buckets(boxes: np.ndarray) -> np.ndarray:
    """Index into :data:`SIZE_BUCKETS` of every box (N, 4), by its longer side."""
    longer = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return np.digitize(longer, SIZE_EDGES)


def scale_item(rgb: np.ndarray, boxes: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """An image resized by ``scale``, and its boxes in the resized image."""
    if scale == 1.0:
        return rgb, boxes
    height, width = rgb.shape[:2]
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(np.ascontiguousarray(rgb), (new_w, new_h), interpolation=interpolation)
    kx, ky = new_w / width, new_h / height  # not quite ``scale``: the size is rounded to whole pixels
    return resized, boxes * np.array([kx, ky, kx, ky])


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def evaluate_people(
    detector: Detector,
    items: Iterable[tuple[np.ndarray, np.ndarray]],
    scale: float = 1.0,
    tile: tuple[int, int] | None = MISSION_TILE,
    overlap: float = 0.2,
    iou: float = 0.45,
) -> dict:
    """Count the people a detector finds, misses and invents on ``items`` of (RGB image, boxes (N, 4) of its people).

    Every image is resized by ``scale`` and cut into tiles; with ``tile=None`` the detector gets it whole. The sizes
    under ``by_size`` are those in the resized image. A ratio with nothing to divide by is None.
    """
    images = false_alarms = 0
    labelled = np.zeros(len(SIZE_BUCKETS), int)
    found = np.zeros(len(SIZE_BUCKETS), int)
    for rgb, boxes in items:
        rgb, boxes = scale_item(rgb, boxes, scale)
        detections = detector.detect(rgb) if tile is None else detect_tiled(detector, rgb, tile, overlap)
        people = [d for d in detections if d.cls == PERSON]
        det_boxes = np.array([d.box for d in people], float).reshape(-1, 4)
        det_conf = np.array([d.conf for d in people], float)
        matched, false_alarm = match_boxes(det_boxes, det_conf, boxes, iou)
        bucket = size_buckets(boxes)
        labelled += np.bincount(bucket, minlength=len(SIZE_BUCKETS))
        found += np.bincount(bucket[matched >= 0], minlength=len(SIZE_BUCKETS))
        false_alarms += int(false_alarm.sum())
        images += 1
    n_labelled, n_found = int(labelled.sum()), int(found.sum())
    return {
        "images": images,
        "people_labelled": n_labelled,
        "found": n_found,
        "missed": n_labelled - n_found,
        "false_alarms": false_alarms,
        "precision": _ratio(n_found, n_found + false_alarms),
        "recall": _ratio(n_found, n_labelled),
        "by_size": {
            name: {"labelled": int(n), "found": int(k), "recall": _ratio(int(k), int(n))}
            for name, n, k in zip(SIZE_BUCKETS, labelled, found, strict=True)
        },
    }
