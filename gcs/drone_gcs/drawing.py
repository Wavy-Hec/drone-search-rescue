"""Colours, shapes and label placement shared by the dashboard and its map. Images are BGR and drawn on in place."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import ArrayLike

Color = tuple[int, int, int]  # BGR
Box = tuple[int, int, int, int]  # pixels (x0, y0, x1, y1), x1 and y1 exclusive


def _bgr(rgb_hex: str) -> Color:
    r, g, b = bytes.fromhex(rgb_hex)
    return b, g, r


# the Tokyo Night colours
PAL: dict[str, Color] = {
    "bg": _bgr("16161e"),
    "panel": _bgr("1f2335"),
    "panel2": _bgr("24283b"),
    "border": _bgr("3b4261"),
    "fg": _bgr("c0caf5"),
    "fg2": _bgr("a9b1d6"),
    "dim": _bgr("737aa2"),
    "blue": _bgr("7aa2f7"),
    "cyan": _bgr("7dcfff"),
    "green": _bgr("9ece6a"),
    "orange": _bgr("ff9e64"),
    "red": _bgr("f7768e"),
    "yellow": _bgr("e0af68"),
    "magenta": _bgr("bb9af7"),
    "white": (245, 245, 245),
    "black": (18, 18, 18),
    "fog": (62, 60, 60),
    "photo_only": (160, 110, 88),
}
OUTLINE: Color = (0, 0, 0)
LABEL_BG: Color = (20, 20, 20)

SAR_CLASSES = ("person", "vehicle", "crate", "barrel", "pallet", "cone", "landing_pad")  # in the order of the legend
CLASS_RGB = {
    # the search-and-rescue site, in the colours of the simulator's label previews
    "person": (230, 25, 75),
    "vehicle": (245, 130, 48),
    "crate": (255, 225, 25),
    "barrel": (60, 180, 75),
    "pallet": (145, 30, 180),
    "cone": (70, 240, 240),
    "landing_pad": (0, 130, 200),
    # the stand-in world
    "car": (214, 38, 38),
    "tent": (36, 92, 222),
    "tarp": (238, 206, 30),
}
_OTHER_CLASS_COLORS = [PAL[name] for name in ("orange", "cyan", "green", "magenta", "yellow", "blue", "red")]


def class_color(name: str) -> Color:
    """Colour of an object class. A class without a fixed colour gets one by its name, the same in every run."""
    if name in CLASS_RGB:
        r, g, b = CLASS_RGB[name]
        return b, g, r
    return _OTHER_CLASS_COLORS[sum(ord(c) for c in name) % len(_OTHER_CLASS_COLORS)]


def pixel(point: Sequence[float]) -> tuple[int, int]:
    """The nearest whole pixel (column, row)."""
    return round(float(point[0])), round(float(point[1]))


def dashed_polyline(
    img: np.ndarray, points: ArrayLike, color: Color, thickness: int = 1, dash: float = 9.0, gap: float = 6.0
) -> None:
    """Draw a dashed line through pixel ``points`` (N, 2). The pattern runs on across the corners."""
    points = np.asarray(points, dtype=np.float64)
    drawing, remaining = True, dash
    for start, end in zip(points[:-1], points[1:], strict=True):
        length = float(np.hypot(*(end - start)))
        if length < 1e-6:
            continue
        direction = (end - start) / length
        pos = 0.0
        while pos < length - 1e-9:
            step = min(remaining, length - pos)
            if drawing:
                a, b = start + direction * pos, start + direction * (pos + step)
                cv2.line(img, pixel(a), pixel(b), color, thickness, cv2.LINE_AA)
            pos += step
            remaining -= step
            if remaining <= 1e-9:
                drawing = not drawing
                remaining = dash if drawing else gap


def blend_poly(img: np.ndarray, points: np.ndarray, color: Color, alpha: float) -> None:
    """Fill the polygon through pixel ``points`` (N, 2) with opacity ``alpha``."""
    height, width = img.shape[:2]
    x0, y0 = np.maximum(np.floor(points.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 2, (width, height))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    filled = roi.copy()
    cv2.fillPoly(filled, [np.round(points - [x0, y0]).astype(np.int32)], color, cv2.LINE_AA)
    cv2.addWeighted(filled, alpha, roi, 1 - alpha, 0, dst=roi)


def overlap_area(a: Box, b: Box) -> int:
    """Number of pixels two boxes share."""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def pick_spot(options: Sequence[Sequence[Box]], taken: Sequence[Box], size: tuple[int, int]) -> int:
    """Index of the first option whose boxes all lie inside an image of ``size`` (w, h) and clear of ``taken``.
    When every option is blocked, the one that hides the fewest pixels."""
    image = (0, 0, *size)

    def hidden(box: Box) -> int:
        outside = (box[2] - box[0]) * (box[3] - box[1]) - overlap_area(box, image)
        return outside + sum(overlap_area(box, other) for other in taken)

    costs = []
    for i, boxes in enumerate(options):
        costs.append(sum(hidden(box) for box in boxes))
        if costs[-1] == 0:
            return i
    return costs.index(min(costs))
