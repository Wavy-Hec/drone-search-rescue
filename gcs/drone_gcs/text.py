"""Anti-aliased TrueType text on OpenCV (BGR) images, with OpenCV's own letters where the fonts are missing."""

from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype")
FONT_FILES = {  # the first one that exists is used
    "sans": ("ubuntu/Ubuntu-R.ttf", "dejavu/DejaVuSans.ttf"),
    "medium": ("ubuntu/Ubuntu-M.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    "bold": ("ubuntu/Ubuntu-B.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    "mono": ("ubuntu/UbuntuMono-R.ttf", "dejavu/DejaVuSansMono.ttf"),
    "mono_bold": ("ubuntu/UbuntuMono-B.ttf", "dejavu/DejaVuSansMono-Bold.ttf"),
}


def _load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | None:
    for name in FONT_FILES[kind]:
        if (FONT_DIR / name).exists():
            return ImageFont.truetype(str(FONT_DIR / name), size)
    return None


class TextRenderer:
    """Draws text and keeps the drawn strings, because the dashboard shows mostly the same ones in every frame."""

    def __init__(self):
        self._font = functools.cache(_load_font)
        self._mask = functools.lru_cache(maxsize=4000)(self._draw_mask)

    def _draw_mask(self, text: str, size: int, kind: str) -> np.ndarray:
        """Opacity (h, w) of ``text``, 0 to 1. The height is that of the font, so baselines line up."""
        font = self._font(kind, size)
        if font is None:
            scale, thickness = size / 30.0, 1 if kind in ("sans", "mono") else 2
            (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            mask = np.zeros((h + base + 2, w + 2), np.uint8)
            cv2.putText(mask, text, (1, h + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
        else:
            mask = Image.new("L", (int(np.ceil(font.getlength(text))) + 2, sum(font.getmetrics())))
            ImageDraw.Draw(mask).text((1, 0), text, fill=255, font=font)
        return np.asarray(mask, dtype=np.float32) / 255.0

    def size(self, text: str, size: int = 14, kind: str = "sans") -> tuple[int, int]:
        """Width and height [px] of ``text`` as :meth:`put` draws it."""
        h, w = self._mask(text, size, kind).shape
        return w, h

    def put(
        self,
        img: np.ndarray,
        text: str,
        x: float,
        y: float,
        size: int = 14,
        color: tuple[int, int, int] = (255, 255, 255),
        kind: str = "sans",
        anchor: str = "lt",
        bg: tuple[int, int, int] | None = None,
        pad: int = 3,
        bg_alpha: float = 1.0,
    ) -> tuple[int, int, int, int]:
        """Draw ``text`` and return its box (x0, y0, x1, y1).

        ``anchor`` says which point of the text lies at (x, y): left, middle or right, then top, middle or bottom.
        ``bg`` is the colour of a box behind the text, ``pad`` px larger than it.
        """
        mask = self._mask(text, size, kind)
        h, w = mask.shape
        x0 = round(x - {"l": 0, "m": w / 2, "r": w}[anchor[0]])
        y0 = round(y - {"t": 0, "m": h / 2, "b": h}[anchor[1]])
        height, width = img.shape[:2]
        if bg is not None:
            rows = slice(max(0, y0 - pad + 1), max(0, y0 + h + pad - 1))
            cols = slice(max(0, x0 - pad), max(0, x0 + w + pad))
            roi = img[rows, cols].astype(np.float32)
            img[rows, cols] = (roi * (1 - bg_alpha) + np.array(bg, np.float32) * bg_alpha).astype(np.uint8)
        top, left, bottom, right = max(0, y0), max(0, x0), min(height, y0 + h), min(width, x0 + w)
        if right > left and bottom > top:
            part = mask[top - y0 : bottom - y0, left - x0 : right - x0, None]
            roi = img[top:bottom, left:right].astype(np.float32)
            img[top:bottom, left:right] = (roi + (np.array(color, np.float32) - roi) * part).astype(np.uint8)
        return x0, y0, x0 + w, y0 + h
