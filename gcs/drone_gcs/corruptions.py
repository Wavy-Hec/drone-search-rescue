"""Image corruptions that make harder detector tests from clean simulator frames.

Images are RGB uint8 (H, W, 3), labels are YOLO rows (see :mod:`drone_gcs.yolo_files`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .yolo_files import Label, pixel_box

HAZE_GREY = 200  # the grey level haze blends towards


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def gaussian_noise(rgb: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Sensor noise with std ``sigma`` [grey levels], independent for every pixel and channel."""
    return _to_uint8(rgb + rng.normal(0.0, sigma, rgb.shape))


def motion_blur(rgb: np.ndarray, length_px: int, angle_deg: float) -> np.ndarray:
    """Blur along a line of ``length_px`` pixels (odd). The angle runs from right (0) towards down (90)."""
    if length_px < 1 or length_px % 2 == 0:
        raise ValueError(f"length_px must be an odd number of pixels, got {length_px}")
    half = (length_px - 1) // 2
    dx, dy = round(half * math.cos(math.radians(angle_deg))), round(half * math.sin(math.radians(angle_deg)))
    kernel = np.zeros((length_px, length_px), np.float32)
    cv2.line(kernel, (half - dx, half - dy), (half + dx, half + dy), 1.0, thickness=1)
    return cv2.filter2D(rgb, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)


def low_light(rgb: np.ndarray, gain: float, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """The pixel values times ``gain``, then sensor noise with std ``noise_sigma`` [grey levels]."""
    return _to_uint8(rgb * gain + rng.normal(0.0, noise_sigma, rgb.shape))


def jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    """The image after JPEG compression at ``quality`` (0-100)."""
    _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def haze(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Blend towards :data:`HAZE_GREY` by ``strength`` (0-1). The contrast drops by the same share."""
    return _to_uint8((1.0 - strength) * rgb + strength * HAZE_GREY)


def occlude(rgb: np.ndarray, boxes: Sequence[Sequence[float]], fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Hide about ``fraction`` of every pixel box (x1, y1, x2, y2) under a strip of ground, as debris would.

    The strip crosses the box from side to side or from top to bottom, at a random place. It is a copy of a random spot
    of the image outside all boxes. Where no spot is large enough, the box stays as it is.
    """
    out = rgb.copy()
    height, width = rgb.shape[:2]
    in_box = np.zeros((height, width), np.int64)
    cells = []  # first and last row, first and last column of every box, the last ones exclusive
    for x1, y1, x2, y2 in boxes:
        r0, r1 = max(0, math.floor(y1)), min(height, math.ceil(y2))
        c0, c1 = max(0, math.floor(x1)), min(width, math.ceil(x2))
        if r1 > r0 and c1 > c0:
            cells.append((r0, r1, c0, c1))
            in_box[r0:r1, c0:c1] = 1
    area = np.pad(in_box.cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # area[r, c]: box pixels above and left of (r, c)
    for r0, r1, c0, c1 in cells:
        box_h, box_w = r1 - r0, c1 - c0
        if rng.random() < 0.5:
            h, w = round(fraction * box_h), box_w
            top, left = r0 + int(rng.integers(0, box_h - h + 1)), c0
        else:
            h, w = box_h, round(fraction * box_w)
            top, left = r0, c0 + int(rng.integers(0, box_w - w + 1))
        if h == 0 or w == 0:
            continue
        # the number of box pixels in every window of h x w pixels, by its top-left corner
        inside = area[h:, w:] - area[:-h, w:] - area[h:, :-w] + area[:-h, :-w]
        free = np.argwhere(inside == 0)
        if len(free) == 0:
            continue
        row, col = free[rng.integers(len(free))]
        out[top : top + h, left : left + w] = rgb[row : row + h, col : col + w]
    return out


def shrink_mosaic(images: Sequence[np.ndarray], labels: Sequence[Sequence[Label]], k: int) -> tuple[np.ndarray, list]:
    """``k * k`` frames of one size in one frame of that size, row by row, and its labels.

    Every object comes out ``k`` times smaller, as if seen by the same camera from ``k`` times the height.
    """
    if len(images) != k * k or len(labels) != k * k:
        raise ValueError(f"shrink_mosaic needs {k * k} frames and their labels, got {len(images)} and {len(labels)}")
    height, width = images[0].shape[:2]
    if any(im.shape != images[0].shape for im in images):
        raise ValueError("shrink_mosaic needs frames of one size")
    rows = [np.hstack(images[r * k : (r + 1) * k]) for r in range(k)]
    tiled = cv2.resize(np.vstack(rows), (width, height), interpolation=cv2.INTER_AREA)
    out = []
    for i, frame_labels in enumerate(labels):
        row, col = divmod(i, k)
        out += [(c, (col + cx) / k, (row + cy) / k, w / k, h / k) for c, cx, cy, w, h in frame_labels]
    return tiled, out


def _hide_objects(fraction: float) -> Callable[[np.ndarray, Sequence[Label], np.random.Generator], np.ndarray]:
    def corrupt(rgb: np.ndarray, labels: Sequence[Label], rng: np.random.Generator) -> np.ndarray:
        height, width = rgb.shape[:2]
        return occlude(rgb, [pixel_box(label, width, height) for label in labels], fraction, rng)

    return corrupt


@dataclass(frozen=True)
class Preset:
    """One corruption: ``frame`` changes each frame and leaves its labels, or ``k * k`` frames go into one with
    :func:`shrink_mosaic`."""

    about: str  # for the reports
    frame: Callable[[np.ndarray, Sequence[Label], np.random.Generator], np.ndarray] | None = None
    k: int = 1


PRESETS = {
    "noise": Preset("sensor noise, std 15 grey levels", lambda rgb, labels, rng: gaussian_noise(rgb, 15.0, rng)),
    "blur": Preset("motion blur over 11 px, horizontal", lambda rgb, labels, rng: motion_blur(rgb, 11, 0.0)),
    "dark": Preset(
        "a quarter of the light (gain 0.25), sensor noise std 6",
        lambda rgb, labels, rng: low_light(rgb, 0.25, 6.0, rng),
    ),
    "jpeg": Preset("JPEG compression at quality 15", lambda rgb, labels, rng: jpeg(rgb, 15)),
    "haze": Preset("haze: halfway to a light grey, half the contrast", lambda rgb, labels, rng: haze(rgb, 0.5)),
    "occlude30": Preset("30 % of every object under a strip of ground", _hide_objects(0.3)),
    "occlude60": Preset("60 % of every object under a strip of ground", _hide_objects(0.6)),
    "altitude2": Preset("2 x 2 frames in one: objects half the size, as from twice the height", k=2),
    "altitude3": Preset("3 x 3 frames in one: objects a third of the size, as from three times the height", k=3),
}
