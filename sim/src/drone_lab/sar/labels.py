"""Read the camera's instance segmentation: which object and class each pixel shows. Needs only numpy.

``info`` is the camera's ``data.info["instance_segmentation"]``: ``idToLabels`` maps the ids in the image to prim paths,
``idToSemantics`` to ``{"class": ...}``. Terrain, trees and the drone have no class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assets import CLASS_IDS, SEMANTIC_TYPE
from .placement import OBJECTS_SUBPATH

CLASS_COLORS = {  # RGB
    "person": (230, 25, 75),
    "vehicle": (245, 130, 48),
    "crate": (255, 225, 25),
    "barrel": (60, 180, 75),
    "pallet": (145, 30, 180),
    "cone": (70, 240, 240),
    "landing_pad": (0, 130, 200),
}

_NO_CLASS = ("BACKGROUND", "UNLABELLED", "UNLABELED")  # what Replicator calls pixels without a label


@dataclass
class InstanceBox:
    """One labelled object in an image."""

    name: str  # "person_03", or the prim path of something that is not part of the site
    label: str
    class_id: int | None  # None for a label that is not one of our classes
    bbox_xyxy: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max [px], inclusive
    pixels: int
    ids: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "class": self.label,
            "class_id": self.class_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "pixels": self.pixels,
            "ids": list(self.ids),
        }


def semantic_label(semantics: dict | str | None) -> str | None:
    """The class in an entry of ``idToSemantics``, given as ``{"class": "cone"}`` or ``"class: cone"``."""
    if isinstance(semantics, dict):
        semantics = semantics.get(SEMANTIC_TYPE)
    if semantics is None:
        return None
    labels = [s.strip() for s in str(semantics).split(":", 1)[-1].split(",")]
    return ",".join(s for s in labels if s and s.upper() not in _NO_CLASS) or None


def object_name_from_path(prim_path: str, site_prim_path: str = "/World/sar") -> str | None:
    """``person_03`` for ``/World/sar/objects/person_03/Root/...``, None for prims outside the site."""
    prefix = f"{site_prim_path}/{OBJECTS_SUBPATH}/"
    return prim_path[len(prefix) :].split("/", 1)[0] if prim_path.startswith(prefix) else None


def _labels_by_id(info: dict | None) -> dict[int, str]:
    labels = {int(i): semantic_label(s) for i, s in ((info or {}).get("idToSemantics") or {}).items()}
    return {i: label for i, label in labels.items() if label is not None}


def instance_boxes(
    seg: np.ndarray, info: dict | None, site_prim_path: str = "/World/sar", min_pixels: int = 1
) -> list[InstanceBox]:
    """The objects in an id image (H, W) or (H, W, 1), largest first."""
    seg = seg.reshape(seg.shape[:2])
    label_of = _labels_by_id(info)
    paths = {int(i): str(path) for i, path in ((info or {}).get("idToLabels") or {}).items()}
    ids_of: dict[str, list[int]] = {}  # an object can have several ids, one per mesh
    for i in np.unique(seg).tolist():
        if i in label_of:
            path = paths.get(i, "unknown")
            ids_of.setdefault(object_name_from_path(path, site_prim_path) or path, []).append(i)
    boxes = []
    for name, ids in ids_of.items():
        ys, xs = np.nonzero(np.isin(seg, ids))
        if len(xs) < min_pixels:
            continue
        label = label_of[ids[0]]
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        boxes.append(InstanceBox(name, label, CLASS_IDS.get(label), bbox, len(xs), tuple(ids)))
    return sorted(boxes, key=lambda b: -b.pixels)


def class_map(seg: np.ndarray, info: dict | None) -> np.ndarray:
    """(H, W) image of class ids, -1 where there is none."""
    seg = seg.reshape(seg.shape[:2])
    out = np.full(seg.shape, -1, dtype=np.int16)
    for i, label in _labels_by_id(info).items():
        if label in CLASS_IDS:
            out[seg == i] = CLASS_IDS[label]
    return out


def colorize_classes(classes: np.ndarray) -> np.ndarray:
    """RGB picture of a :func:`class_map`."""
    out = np.full((*classes.shape, 3), 30, dtype=np.uint8)
    for name, class_id in CLASS_IDS.items():
        out[classes == class_id] = CLASS_COLORS[name]
    return out
