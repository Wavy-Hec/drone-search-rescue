"""The map of the survey: one of three layers, what was planned, flown and found on top, and the legend.

The dashboard draws it live, the report draws the final maps with it.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike

from .drawing import (
    LABEL_BG,
    OUTLINE,
    PAL,
    SAR_CLASSES,
    Box,
    Color,
    blend_poly,
    class_color,
    dashed_polyline,
    pick_spot,
    pixel,
)
from .mapping import GridSpec
from .state import GCSState
from .text import TextRenderer

AA = cv2.LINE_AA

# Where the label of a pin may go, the nearest place first: offset of the text from the pin [px] and the text's anchor.
PIN_LABEL_SPOTS = [
    (12, 0, "lm"),
    (-12, 0, "rm"),
    *((dx, dy, anchor) for row in (16, 32, 48) for dx, anchor in ((12, "lm"), (-12, "rm")) for dy in (-row, row)),
]


def _elevation_lut() -> np.ndarray:
    """(256, 3) BGR colours from low (green) to high (white)."""
    stops = {
        0.00: (34, 102, 92),
        0.18: (64, 145, 96),
        0.38: (150, 188, 108),
        0.58: (226, 206, 132),
        0.78: (190, 128, 80),
        1.00: (246, 240, 232),
    }
    rgb = np.array(list(stops.values()))
    at = np.linspace(0, 1, 256)
    return np.stack([np.interp(at, list(stops), rgb[:, c]) for c in (2, 1, 0)], axis=1).astype(np.uint8)


ELEVATION_LUT = _elevation_lut()
HITS_LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS).reshape(256, 3)


def nice_length(max_length: float) -> float:
    """The largest of 1, 2, 5, 10, 20, 50, ... (or 0.5, 0.2, ...) that is not above ``max_length``."""
    power = 10 ** math.floor(math.log10(max_length))
    return next((m * power for m in (5, 2) if m * power <= max_length), power)


def layout_map_labels(
    pins: Sequence[tuple[int, int]], sizes: Sequence[tuple[int, int]], taken: Sequence[Box], size: tuple[int, int]
) -> list[tuple[int, int, str, Box]]:
    """Text position, anchor and box of every pin's label, on a map of ``size`` (w, h) with text of ``sizes``.
    Placed in order, each keeps clear of ``taken`` and of the labels before it where it can."""
    taken = list(taken)
    spots = []
    for (px, py), (w, h) in zip(pins, sizes, strict=True):
        options = []
        for dx, dy, anchor in PIN_LABEL_SPOTS:
            x0 = px + dx - (w if anchor == "rm" else 0) - 2  # the text's background is 2 px wider on each side
            y0 = py + dy - h // 2 - 1
            options.append((px + dx, py + dy, anchor, (x0, y0, x0 + w + 4, y0 + h + 2)))
        spot = options[pick_spot([(box,) for *_, box in options], taken, size)]
        taken.append(spot[3])
        spots.append(spot)
    return spots


class MapView:
    """The largest north-up picture of ``grid`` that fits into w x h pixels, with a small margin."""

    def __init__(self, grid: GridSpec, w: int, h: int):
        self.grid = grid
        grid_w, grid_h = grid.nx * grid.resolution, grid.ny * grid.resolution
        self.ppm = min((w - 12) / grid_w, (h - 12) / grid_h)  # pixels per metre
        self.w, self.h = max(1, round(grid_w * self.ppm)), max(1, round(grid_h * self.ppm))

    def to_px(self, xy: ArrayLike) -> np.ndarray:
        """Pixels (..., 2) in the picture (column, row; not rounded) of world points (..., 2 or more) [m]."""
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([(xy[..., 0] - self.grid.x_min) * self.ppm, (self.grid.y_max - xy[..., 1]) * self.ppm], axis=-1)

    def pixel(self, xy: ArrayLike) -> tuple[int, int]:
        """The pixel (column, row) of one world point [m]."""
        return pixel(self.to_px(xy))


@dataclass
class CachedLayer:
    """A layer's picture, for which map version it was made, and how long it may be shown after the map changed."""

    key: tuple
    img: np.ndarray
    z_range: tuple[float, float] | None
    built: float
    keep_s: float


class MapRenderer:
    """Draws the map into a region of an image."""

    def __init__(self, text: TextRenderer):
        self.text = text
        self._z_range: tuple[float, float] | None = None
        self._layers: dict[str, CachedLayer] = {}

    def draw(
        self,
        img: np.ndarray,
        state: GCSState,
        layer: str,
        stat: str = "mean",
        show_gt: bool = False,
        active_drone: int | None = None,
        legend_w: int = 170,
        report: bool = False,
    ) -> None:
        """Map and legend. ``report`` leaves out what only matters in flight: camera footprint and waypoint."""
        height, width = img.shape[:2]
        if state.grid is None:
            text = "waiting for MISSION / telemetry ..."
            self.text.put(img, text, width // 2, height // 2, 18, PAL["dim"], anchor="mm")
            return
        view = MapView(state.grid, width - legend_w, height)
        x0, y0 = (width - legend_w - view.w) // 2, (height - view.h) // 2
        picture, z_range = self._layer(state, layer, stat, view.w, view.h)
        map_img = img[y0 : y0 + view.h, x0 : x0 + view.w]
        map_img[:] = picture
        self._grid_lines(map_img, view)
        self._plan(map_img, view, state)
        if not report:
            self._footprints(map_img, view, state)
        self._trails(map_img, view, state)
        if not report and not state.ended:
            self._waypoints(map_img, view, state)
        self._landing_pad(map_img, view, state)
        if show_gt:
            self._ground_truth(map_img, view, state)
        self._objects(map_img, view, state, report)
        self._drones(map_img, view, state, active_drone, report)
        self._scale_and_north(map_img, view)
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + view.w, y0 + view.h), PAL["border"], 1)
        self._legend(img[:, width - legend_w :], state, layer, stat, z_range, report)

    def _layer(
        self, state: GCSState, layer: str, stat: str, w: int, h: int
    ) -> tuple[np.ndarray, tuple[float, float] | None]:
        """Picture (h, w) of a layer, north up, and the colour range [m] of the elevation layer.

        While the map changes, a layer is rebuilt after three times its own build time, at the latest after 0.5 s.
        So a 40 m map (6 ms) follows in every frame, and a 250 m map (60 ms) does not slow the station down.
        """
        settings = (stat, w, h)
        key = (*settings, state.elevation.version, state.mosaic.version)
        cached = self._layers.get(layer)
        if cached is not None:
            if cached.key == key:
                return cached.img, cached.z_range
            if cached.key[:3] == settings and time.monotonic() - cached.built < cached.keep_s:
                return cached.img, cached.z_range
        start = time.monotonic()
        z_range = None
        if layer == "photo":
            img = self._photo(state)
            interpolation = cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LINEAR
        elif layer == "coverage":
            img, interpolation = self._coverage(state), cv2.INTER_NEAREST
        else:
            img, z_range = self._elevation(state, stat)
            interpolation = cv2.INTER_NEAREST if w >= img.shape[1] else cv2.INTER_AREA
        img = cv2.resize(np.ascontiguousarray(img[::-1]), (w, h), interpolation=interpolation)
        now = time.monotonic()
        self._layers[layer] = CachedLayer(key, img, z_range, now, min(0.5, 3 * (now - start)))
        return img, z_range

    def _elevation_range(self, state: GCSState, z: np.ndarray) -> tuple[float, float]:
        """Heights [m] at the two ends of the colour scale: the mission's, else those of the map so far."""
        if state.z_range is not None:
            return state.z_range
        known = np.isfinite(z)
        if not known.any():
            return 0.0, 1.0
        lo, hi = np.percentile(z[known], [1, 99.5])
        if hi - lo < 1.0:
            middle = 0.5 * (lo + hi)
            lo, hi = middle - 0.5, middle + 0.5
        if self._z_range is None:
            self._z_range = (float(lo), float(hi))
        else:  # follow slowly, so the colours do not flicker while the map grows
            a = 0.15
            self._z_range = ((1 - a) * self._z_range[0] + a * lo, (1 - a) * self._z_range[1] + a * hi)
        return self._z_range

    def _elevation(self, state: GCSState, stat: str) -> tuple[np.ndarray, tuple[float, float]]:
        """Heights as colours with hill shading, one pixel per cell, and the colour range."""
        elevation = state.elevation
        z = elevation.layer(stat)
        known = elevation.known
        lo, hi = self._elevation_range(state, z)
        norm = np.clip((np.nan_to_num(z, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
        colors = ELEVATION_LUT[(norm * 255).astype(np.uint8)].astype(np.float32)

        mean = elevation.mean()
        filled = np.where(known, mean, np.nanmean(mean) if known.any() else 0.0)
        gy, gx = np.gradient(filled.astype(np.float64), elevation.grid.resolution)
        azimuth, altitude = math.radians(135.0), math.radians(45.0)  # light from the north-west (counted from +x)
        lx, ly = math.cos(altitude) * math.cos(azimuth), math.cos(altitude) * math.sin(azimuth)
        lz = math.sin(altitude)
        shade = (-gx * lx - gy * ly + lz) / np.sqrt(gx * gx + gy * gy + 1.0)
        inner = known.copy()  # cells with four known neighbours: elsewhere the slope is not real
        inner[1:, :] &= known[:-1, :]
        inner[:-1, :] &= known[1:, :]
        inner[:, 1:] &= known[:, :-1]
        inner[:, :-1] &= known[:, 1:]
        shade = np.where(inner, np.clip(shade, 0, 1), lz)
        colors *= (0.55 + 0.6 * shade)[..., None]

        img = np.clip(colors, 0, 255).astype(np.uint8)
        img[~known] = PAL["fog"]
        return img, (lo, hi)

    def _photo(self, state: GCSState) -> np.ndarray:
        img = np.ascontiguousarray(state.mosaic.rgb[..., ::-1])
        img[~state.mosaic.filled] = PAL["fog"]
        return img

    def _coverage(self, state: GCSState) -> np.ndarray:
        """Ray hits per cell on a logarithmic scale, and the cells that only a photo has seen."""
        grid = state.elevation.grid
        hits = state.elevation.count.astype(np.float32)
        scanned = hits > 0
        img = np.empty((*grid.shape, 3), np.uint8)
        img[:] = PAL["fog"]
        k = state.mosaic.grid.nx // grid.nx  # the photo grid has k x k cells in every elevation cell
        photo = state.mosaic.filled.reshape(grid.ny, k, grid.nx, k).any(axis=(1, 3))
        img[photo & ~scanned] = PAL["photo_only"]
        if scanned.any():
            level = np.log1p(hits[scanned])
            top = max(np.log1p(64.0), float(level.max()))
            img[scanned] = HITS_LUT[np.clip(40 + 215 * level / top, 0, 255).astype(np.uint8)]
        return img

    def _grid_lines(self, img: np.ndarray, view: MapView) -> None:
        grid = view.grid
        step = nice_length(max(grid.nx, grid.ny) * grid.resolution / 6)
        lines = img.copy()
        for x in np.arange(math.ceil(grid.x_min / step) * step, grid.x_max, step):
            column = view.pixel((x, 0))[0]
            cv2.line(lines, (column, 0), (column, view.h - 1), (255, 255, 255), 1)
        for y in np.arange(math.ceil(grid.y_min / step) * step, grid.y_max, step):
            row = view.pixel((0, y))[1]
            cv2.line(lines, (0, row), (view.w - 1, row), (255, 255, 255), 1)
        cv2.addWeighted(lines, 0.07, img, 0.93, 0, dst=img)

    def _plan(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        """The survey area and the planned path."""
        x_min, x_max, y_min, y_max = state.area
        x, y = view.pixel((x_min, y_max))
        cv2.rectangle(img, (x, y), view.pixel((x_max, y_min)), PAL["fg2"], 1, AA)
        self.text.put(img, "survey area", x + 4, y + 3, 12, PAL["fg2"], bg=PAL["black"], pad=2, bg_alpha=0.45)
        if state.planned_path is not None and len(state.planned_path) > 1:
            path = view.to_px(state.planned_path)
            dashed_polyline(img, path, OUTLINE, 3)
            dashed_polyline(img, path, PAL["cyan"])
            for point in path:
                cv2.circle(img, pixel(point), 2, PAL["cyan"], -1, AA)

    def _footprints(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        """The ground each drone's camera sees."""
        for drone in state.drones.values():
            corners = state.footprint(drone.camera) if drone.camera is not None else None
            if corners is not None:
                polygon = view.to_px(corners)
                blend_poly(img, polygon, PAL["cyan"], 0.18)
                cv2.polylines(img, [np.round(polygon).astype(np.int32)], True, PAL["cyan"], 1, AA)

    def _trails(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        for drone in state.drones.values():
            trail = drone.trail_array()  # t, x, y, z
            if len(trail) > 1:
                points = np.round(view.to_px(trail[:, 1:3])).astype(np.int32)
                cv2.polylines(img, [points], False, OUTLINE, 4, AA)
                cv2.polylines(img, [points], False, PAL["orange"], 2, AA)

    def _waypoints(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        """Every flying drone's current waypoint and the carrot it follows."""
        path = state.planned_path
        for drone in state.drones.values():
            if drone.phase == "landed":
                continue
            if path is not None and drone.wp_index is not None and 0 <= drone.wp_index < len(path):
                index = int(drone.wp_index)
                x, y = view.pixel(path[index])
                cv2.circle(img, (x, y), 9, OUTLINE, 3, AA)
                cv2.circle(img, (x, y), 9, PAL["yellow"], 2, AA)
                self.text.put(
                    img,
                    f"WP {index + 1}",
                    x + 12,
                    y,
                    12,
                    PAL["yellow"],
                    "medium",
                    "lm",
                    bg=PAL["black"],
                    pad=2,
                    bg_alpha=0.55,
                )
            if drone.carrot is not None:
                cv2.drawMarker(img, view.pixel(drone.carrot), PAL["magenta"], cv2.MARKER_CROSS, 9, 2, AA)

    def _landing_pad(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        if state.home is not None:
            x, y = view.pixel(state.home)
            cv2.circle(img, (x, y), 11, OUTLINE, 3, AA)
            cv2.circle(img, (x, y), 11, PAL["white"], 1, AA)
            self.text.put(img, "H", x, y, 13, PAL["white"], "bold", anchor="mm")

    def _ground_truth(self, img: np.ndarray, view: MapView, state: GCSState) -> None:
        for truth in state.gt_objects or []:
            if truth.get("pos") is not None:
                x, y = view.pixel(truth["pos"])
                cv2.rectangle(img, (x - 6, y - 6), (x + 6, y + 6), PAL["white"], 1, AA)

    def _objects(self, img: np.ndarray, view: MapView, state: GCSState, report: bool) -> None:
        """Pins of the found objects, then the labels of the confirmed ones, where they hide nothing."""
        length, bar_x, bar_y = self._scale_bar(view)[1:]
        north_x, north_y = self._north_arrow(view)
        taken = [
            (bar_x - 8, bar_y - 22, bar_x + length + 11, bar_y + 10),
            (north_x - 18, north_y - 15, north_x + 18, north_y + 32),
        ]
        if report or state.ended:  # the drones stay where they are, often on the pin of the landing pad
            for drone in state.drones.values():
                if drone.pos is not None:
                    x, y = view.pixel(drone.pos)
                    taken.append((x - 22, y - 22, x + 22, y + 22))
        labels, pins = [], []
        for ob in sorted(state.tracker.objects, key=lambda o: o.id):
            x, y = view.pixel(ob.pos)
            color = class_color(ob.cls)
            if not state.tracker.is_confirmed(ob):
                cv2.circle(img, (x, y), 6, color, 2, AA)
                continue
            cv2.circle(img, (x, y), 8, OUTLINE, -1, AA)
            cv2.circle(img, (x, y), 6, color, -1, AA)
            cv2.circle(img, (x, y), 8, PAL["white"], 1, AA)
            taken.append((x - 9, y - 9, x + 9, y + 9))
            labels.append(f"{ob.cls} {ob.conf:.2f}")
            pins.append((x, y))
        sizes = [self.text.size(label, 12, "medium") for label in labels]
        spots = layout_map_labels(pins, sizes, taken, (view.w, view.h))
        for label, pin, (x, y, anchor, _) in zip(labels, pins, spots, strict=True):
            if y != pin[1]:
                cv2.line(img, pin, (x, y), PAL["white"], 1, AA)
            self.text.put(img, label, x, y, 12, PAL["white"], "medium", anchor, bg=LABEL_BG, pad=2, bg_alpha=0.6)

    def _drones(self, img: np.ndarray, view: MapView, state: GCSState, active_drone: int | None, report: bool) -> None:
        scale = 1.2 if report else 1.0
        for drone in state.drones.values():
            if drone.pos is None:
                continue
            at = view.to_px(drone.pos)
            ahead = np.array([math.cos(drone.yaw), -math.sin(drone.yaw)])
            side = np.array([-ahead[1], ahead[0]])
            tail = at - ahead * 9 * scale
            corners = [
                at + ahead * 16 * scale,
                tail + side * 10 * scale,
                at - ahead * 4 * scale,
                tail - side * 10 * scale,
            ]
            arrow = np.round(corners).astype(np.int32)
            color = PAL["white"] if active_drone in (None, drone.drone_id) else PAL["fg2"]
            cv2.circle(img, (int(at[0]), int(at[1])), int(17 * scale), OUTLINE, 2, AA)
            cv2.fillPoly(img, [arrow], color, AA)
            cv2.polylines(img, [arrow], True, OUTLINE, 1, AA)
            if len(state.drones) > 1:
                self.text.put(img, f"d{drone.drone_id}", at[0] + 14, at[1] - 14, 12, color, "medium")

    @staticmethod
    def _scale_bar(view: MapView) -> tuple[float, int, int, int]:
        """The bar's length [m] and [px], and the pixel (x, y) of its left end."""
        length = nice_length(150 / view.ppm)
        return length, round(length * view.ppm), 14, view.h - 18

    @staticmethod
    def _north_arrow(view: MapView) -> tuple[int, int]:
        """The pixel (x, y) of the arrow's tip."""
        return view.w - 24, 18

    def _scale_and_north(self, img: np.ndarray, view: MapView) -> None:
        length_m, length, x, y = self._scale_bar(view)
        cv2.rectangle(img, (x - 8, y - 22), (x + length + 10, y + 9), LABEL_BG, -1)
        cv2.line(img, (x, y), (x + length, y), PAL["white"], 2)
        for tick in (x, x + length // 2, x + length):
            cv2.line(img, (tick, y - 5), (tick, y + 4), PAL["white"], 1)
        self.text.put(img, f"{length_m:g} m", x + length // 2, y - 6, 12, PAL["white"], "medium", anchor="mb")

        x, y = self._north_arrow(view)
        cv2.circle(img, (x, y + 14), 17, LABEL_BG, -1, AA)
        arrow = np.array([[x, y + 2], [x - 7, y + 24], [x, y + 18], [x + 7, y + 24]], np.int32)
        cv2.fillPoly(img, [arrow], PAL["white"], AA)
        self.text.put(img, "N", x, y - 1, 12, PAL["white"], "bold", anchor="mb")

    def _legend(
        self,
        img: np.ndarray,
        state: GCSState,
        layer: str,
        stat: str,
        z_range: tuple[float, float] | None,
        report: bool,
    ) -> None:
        y = self._legend_layer(img, state, layer, stat, z_range)
        y = self._legend_symbols(img, y, state, report)
        self._legend_classes(img, y, state)
        self._legend_numbers(img, state)

    def _swatch(self, img: np.ndarray, y: int, color: Color, label: str) -> None:
        cv2.rectangle(img, (10, y), (26, y + 12), color, -1)
        self.text.put(img, label, 34, y + 6, 12, PAL["fg2"], anchor="lm")

    def _legend_layer(
        self, img: np.ndarray, state: GCSState, layer: str, stat: str, z_range: tuple[float, float] | None
    ) -> int:
        """Name and colours of the layer. Returns the next free row, like the other parts of the legend."""
        put = self.text.put
        title = {"elevation": f"ELEVATION ({stat})", "photo": "ORTHOMOSAIC", "coverage": "COVERAGE"}[layer]
        put(img, title, 10, 8, 13, PAL["fg"], "bold")
        x, y = 10, 32
        if layer == "coverage":
            many, few = (tuple(int(c) for c in HITS_LUT[i]) for i in (250, 60))
            swatches = [(many, "many ray hits"), (few, "few ray hits"), (PAL["photo_only"], "photo only")]
            for color, label in [*swatches, (PAL["fog"], "unknown")]:
                self._swatch(img, y, color, label)
                y += 20
            return y + 4
        if layer == "elevation":
            bar_h, bar_w = 150, 16
            levels = np.linspace(255, 0, bar_h).astype(np.uint8)
            img[y : y + bar_h, x : x + bar_w] = ELEVATION_LUT[levels][:, None]
            cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), PAL["border"], 1)
            lo, hi = z_range
            for share, height in ((0.0, hi), (0.5, 0.5 * (lo + hi)), (1.0, lo)):
                row = int(y + share * (bar_h - 1))
                cv2.line(img, (x + bar_w, row), (x + bar_w + 4, row), PAL["fg2"], 1)
                put(img, f"{height:+.1f} m", x + bar_w + 8, row, 12, PAL["fg2"], "mono", anchor="lm")
            y += bar_h + 10
        else:
            put(img, "camera pixels on", x, y, 12, PAL["fg2"])
            put(img, f"the map ({state.mosaic.mode} view)", x, y + 15, 12, PAL["fg2"])
            y += 36
        self._swatch(img, y, PAL["fog"], "unknown")
        return y + 22

    @staticmethod
    def _rule(img: np.ndarray, y: int) -> int:
        cv2.line(img, (10, y + 6), (img.shape[1] - 10, y + 6), PAL["border"], 1)
        return y + 16

    def _legend_symbols(self, img: np.ndarray, y: int, state: GCSState, report: bool) -> int:
        labels = ["planned path", "flown trail", "drone + heading"]
        if not report:
            labels += ["current waypoint", "camera footprint"]
        labels += ["object (confirmed)", "tentative"]
        if state.gt_objects:
            labels.append("ground truth (g)")
        y = self._rule(img, y)
        for label in labels:
            self._symbol(img, label, 10, y + 7)
            self.text.put(img, label, 40, y + 7, 12, PAL["fg2"], anchor="lm")
            y += 19
        return y

    @staticmethod
    def _symbol(img: np.ndarray, label: str, x: int, y: int) -> None:
        """The map symbol named ``label``, 22 px wide from ``x`` on, with its middle at row ``y``."""
        middle = (x + 11, y)
        if label == "planned path":
            dashed_polyline(img, [(x, y), (x + 22, y)], PAL["cyan"], dash=5, gap=3)
        elif label == "flown trail":
            cv2.line(img, (x, y), (x + 22, y), PAL["orange"], 2, AA)
        elif label == "drone + heading":
            arrow = np.array([[x + 22, y], [x + 6, y - 6], [x + 10, y], [x + 6, y + 6]], np.int32)
            cv2.fillPoly(img, [arrow], PAL["white"], AA)
        elif label == "current waypoint":
            cv2.circle(img, middle, 6, PAL["yellow"], 2, AA)
        elif label == "camera footprint":
            cv2.rectangle(img, (x + 3, y - 6), (x + 19, y + 6), PAL["cyan"], 1)
        elif label == "object (confirmed)":
            cv2.circle(img, middle, 6, PAL["red"], -1, AA)
            cv2.circle(img, middle, 7, PAL["white"], 1, AA)
        elif label == "tentative":
            cv2.circle(img, middle, 5, PAL["red"], 2, AA)
        elif label == "ground truth (g)":
            cv2.rectangle(img, (x + 5, y - 6), (x + 17, y + 6), PAL["white"], 1)

    def _legend_classes(self, img: np.ndarray, y: int, state: GCSState) -> None:
        """Confirmed objects per class: the classes of the site first, with the people on top."""
        counts = Counter(ob.cls for ob in state.tracker.confirmed())
        if not counts:
            return
        order = {name: i for i, name in enumerate(SAR_CLASSES)}
        y = self._rule(img, y)
        for name in sorted(counts, key=lambda c: (order.get(c, len(order)), c))[:9]:
            color, font = (PAL["fg"], "medium") if name == "person" else (PAL["fg2"], "sans")
            cv2.circle(img, (21, y + 7), 6, class_color(name), -1, AA)
            self.text.put(img, name.replace("_", " "), 40, y + 7, 12, color, font, anchor="lm")
            self.text.put(img, str(counts[name]), img.shape[1] - 14, y + 7, 12, color, "mono", anchor="rm")
            y += 19

    def _legend_numbers(self, img: np.ndarray, state: GCSState) -> None:
        """Grid and coverage, at the bottom."""
        scanned, photographed = state.coverage()
        lines = [
            f"grid {state.grid.nx}x{state.grid.ny} @ {state.grid.resolution:g} m",
            f"scan cover {100 * scanned:5.1f} %",
            f"photo cover {100 * photographed:5.1f} %",
            f"hits {state.elevation.n_points:,}",
        ]
        if state.auto_grid:
            lines.insert(0, "AUTO GRID (no MISSION)")
        y = img.shape[0] - 10 - 16 * len(lines)
        for line in lines:
            self.text.put(img, line, 10, y, 12, PAL["dim"], "mono")
            y += 16
