"""A synthetic survey area as a height map with colours: hills, a road, buildings, trees and coloured objects.

It can be scanned with a grid of downward rays, like Isaac Lab's ``RayCaster``, and photographed with depth. The same
seed gives the same world.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike

from ..geometry import PinholeCamera
from ..mapping import GridSpec, area_tuple

# The colours do not occur in the terrain, so the colour-blob detector can find the objects. Sizes in metres.
OBJECT_CLASSES: dict[str, dict] = {
    "car": {"color": (214, 38, 38), "size": (4.2, 1.9), "height": 1.5, "shape": "rect", "count": 3},
    "tent": {"color": (36, 92, 222), "size": (2.6, 2.6), "height": 1.3, "shape": "pyramid", "count": 2},
    "person": {"color": (210, 40, 190), "size": (0.7, 0.7), "height": 1.75, "shape": "disc", "count": 3},
    "tarp": {"color": (238, 206, 30), "size": (3.0, 2.0), "height": 0.05, "shape": "rect", "count": 2},
}
ROOF_COLORS = ((132, 132, 136), (98, 106, 120), (172, 162, 142), (112, 112, 108))
SKY_COLOR = (150, 175, 205)
N_HILLS, N_BUILDINGS, N_TREES = 7, 4, 10
MARGIN = 16.0  # m of terrain around the area
RESOLUTION = 0.05  # m per cell of the height map
SUN_AZIMUTH, SUN_ELEVATION = math.radians(225.0), math.radians(50.0)


@dataclass
class FakeObject:
    """A coloured object of the world; ``z`` is the ground height at its centre."""

    id: int
    cls: str
    x: float
    y: float
    z: float
    yaw: float
    size: tuple[float, float]
    height: float
    shape: str

    def to_gt(self) -> dict:
        """The object as an entry of a GT_OBJECTS message."""
        return {
            "id": self.id,
            "class": self.cls,
            "pos": [round(self.x, 4), round(self.y, 4), round(self.z, 4)],
            "size": [*self.size, self.height],
            "yaw": round(self.yaw, 4),
        }


def _lookup(image: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _smooth_noise(rng: np.random.Generator, shape: tuple[int, int], cells: int) -> np.ndarray:
    """Noise in [0, 1] that varies over ``1 / cells`` of the image."""
    small = rng.random((cells, cells)).astype(np.float32)
    big = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    lo, hi = float(big.min()), float(big.max())
    return (big - lo) / (hi - lo)


class FakeWorld:
    """The world over ``area`` (x_min, x_max, y_min, y_max) [m] and a margin around it."""

    def __init__(self, area: Any, seed: int = 0):
        self.area = area_tuple(area)
        x0, x1, y0, y1 = self.area
        self.grid = GridSpec.from_bounds(x0 - MARGIN, x1 + MARGIN, y0 - MARGIN, y1 + MARGIN, RESOLUTION)
        xs, ys = self.grid.cell_centers()
        self._X, self._Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))

        rng = np.random.default_rng(seed)
        self.ground = self._make_ground(rng)
        self.height = self.ground.copy()
        self._albedo = self._paint_ground(rng)
        self._occupied: list[tuple[float, float, float]] = []  # x, y, radius of everything placed so far
        self.objects: list[FakeObject] = []
        self._add_buildings(rng)
        self._add_trees(rng)
        for cls, spec in OBJECT_CLASSES.items():
            for _ in range(spec["count"]):
                self._add_object(rng, cls)

        self.hmin = float(self.height.min())
        self.hmax = float(self.height.max())
        self.texture = np.clip(self._albedo * self._shade()[..., None], 0, 255).astype(np.uint8)
        self._ray_cache: dict = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fake-render")

    def close(self) -> None:
        """Stop the render threads."""
        self._pool.shutdown(wait=False)

    def _make_ground(self, rng: np.random.Generator) -> np.ndarray:
        """Hills and a hollow or two on a gentle slope."""
        x0, x1, y0, y1 = self.area
        X, Y = self._X, self._Y
        ground = np.zeros(self.grid.shape, np.float32)
        for k in range(N_HILLS):
            cx, cy = rng.uniform(x0 - 5, x1 + 5), rng.uniform(y0 - 5, y1 + 5)
            amp = rng.uniform(0.6, 2.2) * (1 if k % 4 else -0.4)
            sig = rng.uniform(4.0, 9.0)
            ground += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sig * sig)).astype(np.float32)
        slope = rng.uniform(0, 2 * math.pi)
        ground += 0.015 * (np.cos(slope) * X + np.sin(slope) * Y)
        ground -= float(np.percentile(ground, 1))
        return ground

    def _paint_ground(self, rng: np.random.Generator) -> np.ndarray:
        """Colours of the ground: grass and a dirt road."""
        shape = self.grid.shape
        coarse = _smooth_noise(rng, shape, 9)[..., None]
        fine = _smooth_noise(rng, shape, 37)[..., None]
        dark = np.array([84, 124, 58], np.float32)
        light = np.array([118, 146, 74], np.float32)
        grass = dark + (light - dark) * (0.6 * coarse + 0.4 * fine)
        grass += rng.normal(0, 5.0, (*shape, 1)).astype(np.float32)
        self._road_phase = float(rng.uniform(0, 3))
        road = np.clip(1.6 - np.abs(self._Y - self._road_y(self._X)), 0.0, 1.0)[..., None]
        dirt = np.array([166, 147, 116], np.float32) + rng.normal(0, 6.0, (*shape, 1)).astype(np.float32)
        return grass * (1 - road) + dirt * road

    def _road_y(self, x: ArrayLike) -> np.ndarray:
        """Centre line of the road, a wave through the middle of the area."""
        x0, x1, y0, y1 = self.area
        return 0.5 * (y0 + y1) + 0.25 * (y1 - y0) * np.sin((x - x0) / (x1 - x0) * 2.4 + self._road_phase)

    def _find_place(
        self,
        rng: np.random.Generator,
        draw_size: Callable[[], tuple[float, float, float]],
        edge: float,
        road_clearance: float | None = None,
        attempts: int = 60,
    ) -> tuple[float, float, float, float] | None:
        """Position and size (x, y, size_x, size_y) of a free spot, or ``None`` if there was none in all attempts.

        ``draw_size`` gives the size and the radius to keep free; ``edge`` is the distance to the edge of the area."""
        x0, x1, y0, y1 = self.area
        for _ in range(attempts):
            sx, sy, r = draw_size()
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if not (x0 + r + edge <= x <= x1 - r - edge and y0 + r + edge <= y <= y1 - r - edge):
                continue
            if road_clearance is not None and abs(y - float(self._road_y(x))) < r + road_clearance:
                continue
            if all(math.hypot(x - ox, y - oy) > r + other + 0.8 for ox, oy, other in self._occupied):
                self._occupied.append((x, y, r))
                return x, y, sx, sy
        return None

    def _footprint(
        self, cx: float, cy: float, yaw: float, sx: float, sy: float, disc: bool
    ) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray, np.ndarray]:
        """The cells under a rectangle or disc: a window of the grid, and in it the mask, the profile (1 in the middle,
        0 at the edge) and the distance from the centre along ``yaw``."""
        g = self.grid
        r = 0.5 * math.hypot(sx, sy) + 0.1
        (ix0, ix1), (iy0, iy1), _ = g.cell_index(np.array([cx - r, cx + r]), np.array([cy - r, cy + r]))
        window = slice(max(0, iy0), min(g.ny, iy1 + 2)), slice(max(0, ix0), min(g.nx, ix1 + 2))
        dx, dy = self._X[window] - cx, self._Y[window] - cy
        along = dx * math.cos(yaw) + dy * math.sin(yaw)
        across = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if disc:
            distance = np.hypot(along, across) / (0.5 * sx)
            inside = distance <= 1.0
        else:
            distance = np.maximum(np.abs(along) / (sx / 2), np.abs(across) / (sy / 2))
            inside = (np.abs(along) <= sx / 2) & (np.abs(across) <= sy / 2)
        return window, inside, np.clip(1 - distance, 0, 1), along

    def _add_buildings(self, rng: np.random.Generator) -> None:
        def draw_size():
            sx, sy = rng.uniform(5.0, 9.0), rng.uniform(4.0, 7.0)
            return sx, sy, 0.5 * math.hypot(sx, sy)

        roof_colors = itertools.cycle(ROOF_COLORS)
        for _ in range(N_BUILDINGS):
            place = self._find_place(rng, draw_size, edge=0.5, road_clearance=2.0)
            if place is None:
                continue
            x, y, sx, sy = place
            yaw = rng.uniform(-0.6, 0.6)
            wall = rng.uniform(2.5, 5.0)
            window, inside, profile, _ = self._footprint(x, y, yaw, sx, sy, disc=False)
            self.height[window][inside] = float(self.ground[window][inside].max()) + wall
            color = np.array(next(roof_colors), np.float32)
            albedo = self._albedo[window]
            albedo[inside] = color + rng.normal(0, 3.0, (int(inside.sum()), 3))
            albedo[inside & (profile < 0.08)] = color * 0.75

    def _add_trees(self, rng: np.random.Generator) -> None:
        def draw_size():
            radius = rng.uniform(1.2, 2.2)
            return 2 * radius, 2 * radius, radius

        for _ in range(N_TREES):
            place = self._find_place(rng, draw_size, edge=-1.5, road_clearance=1.0)
            if place is None:
                continue
            x, y, sx, sy = place
            tall = rng.uniform(3.0, 6.0)
            window, inside, profile, _ = self._footprint(x, y, 0.0, sx, sy, disc=True)
            crown = float(self.ground[window][inside].mean()) + tall * np.power(profile, 0.6)
            height = self.height[window]
            height[inside] = np.maximum(height[inside], crown[inside])
            color = np.array([46, 92, 40], np.float32)
            noise = rng.normal(0, 4.0, (int(inside.sum()), 3))
            self._albedo[window][inside] = color * (0.75 + 0.35 * profile[inside, None]) + noise

    def _add_object(self, rng: np.random.Generator, cls: str) -> None:
        spec = OBJECT_CLASSES[cls]
        sx, sy = spec["size"]
        radius = 0.5 * math.hypot(sx, sy)
        place = self._find_place(rng, lambda: (sx, sy, radius), edge=1.5, attempts=200)
        if place is None:
            return
        x, y, _, _ = place
        yaw = rng.uniform(-math.pi, math.pi)
        window, inside, profile, along = self._footprint(x, y, yaw, sx, sy, disc=spec["shape"] == "disc")
        z = float(self.ground[window][inside].mean())
        top, color = z + spec["height"], np.array(spec["color"], np.float32)
        if spec["shape"] == "pyramid":
            top = z + spec["height"] * profile[inside]
            color = color * (0.8 + 0.25 * profile[inside, None])
        height, albedo = self.height[window], self._albedo[window]
        height[inside] = np.maximum(height[inside], top)
        albedo[inside] = color
        if cls == "car":
            windscreen = inside & (along > 0.15 * sx) & (along < 0.32 * sx)
            albedo[windscreen] = color * 0.55
        number = len(self.objects) + 1
        self.objects.append(FakeObject(number, cls, x, y, z, yaw, (sx, sy), spec["height"], spec["shape"]))

    def _shade(self) -> np.ndarray:
        """Brightness of every cell in the sun, from its slope and the shadows on it."""
        az, el = SUN_AZIMUTH, SUN_ELEVATION
        sun = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], np.float32)
        slope_y, slope_x = np.gradient(self.height, self.grid.resolution)
        normal = np.stack([-slope_x, -slope_y, np.ones_like(slope_x)], -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        return (0.42 + 0.58 * np.clip(normal @ sun, 0, 1)) * (1.0 - 0.38 * self._shadows())

    def _shadows(self) -> np.ndarray:
        """1 in the shadow, 0 in the sun, with soft edges. Every cell looks towards the sun for something in the way."""
        h = self.height
        ny, nx = h.shape
        tan_el = math.tan(SUN_ELEVATION)
        steps = int(math.ceil((self.hmax - self.hmin) / (self.grid.resolution * tan_el))) + 1
        shadow = np.zeros(h.shape, bool)
        for k in range(1, steps + 1, 2):
            ox, oy = int(round(k * math.cos(SUN_AZIMUTH))), int(round(k * math.sin(SUN_AZIMUTH)))
            blocker = h[max(0, oy) : ny + min(0, oy), max(0, ox) : nx + min(0, ox)]
            here = slice(max(0, -oy), ny - max(0, oy)), slice(max(0, -ox), nx - max(0, ox))
            distance = math.hypot(ox, oy) * self.grid.resolution
            shadow[here] |= blocker > h[here] + distance * tan_el + 0.02
        return cv2.GaussianBlur(shadow.astype(np.float32), (5, 5), 1.2)

    def height_at(self, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Terrain height at the world points (x, y), interpolated; same shape as ``x``."""
        g = self.grid
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        mx = ((x.reshape(1, -1) - g.x_min) / g.resolution - 0.5).astype(np.float32)
        my = ((y.reshape(1, -1) - g.y_min) / g.resolution - 0.5).astype(np.float32)
        n = 30000  # cv2.remap takes less than 32767 columns
        parts = [_lookup(self.height, mx[:, i : i + n], my[:, i : i + n]) for i in range(0, mx.size, n)]
        return np.concatenate(parts, axis=1).reshape(x.shape).astype(np.float64)

    def truth_on_grid(self, grid: GridSpec) -> np.ndarray:
        """Mean terrain height over each cell of ``grid``."""
        k = max(1, int(math.ceil(grid.resolution / self.grid.resolution)))  # samples per cell and axis
        offset = (np.arange(k) + 0.5) / k * grid.resolution
        xs = grid.x_min + np.arange(grid.nx)[:, None] * grid.resolution + offset
        ys = grid.y_min + np.arange(grid.ny)[:, None] * grid.resolution + offset
        X, Y = np.meshgrid(xs.reshape(-1), ys.reshape(-1))
        h = self.height_at(X, Y).reshape(grid.ny, k, grid.nx, k)
        return h.mean(axis=(1, 3)).astype(np.float32)

    def gt_objects(self) -> list[dict]:
        """The objects as a GT_OBJECTS message lists them."""
        return [o.to_gt() for o in self.objects]

    def scan_grid(
        self,
        origin: ArrayLike,
        yaw: float,
        size: tuple[float, float] = (5.0, 5.0),
        resolution: float = 0.25,
        noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hits (N, 3) of a grid of downward rays around ``origin``, turned by ``yaw``, and whether each ray hit (N,).

        ``noise`` is the standard deviation of the hit heights [m], drawn from ``rng``."""
        x0, y0, z0 = np.asarray(origin, dtype=np.float64)
        gx = np.arange(-size[0] / 2, size[0] / 2 + 1e-9, resolution)
        gy = np.arange(-size[1] / 2, size[1] / 2 + 1e-9, resolution)
        GX, GY = (a.ravel() for a in np.meshgrid(gx, gy))
        c, s = math.cos(yaw), math.sin(yaw)
        x = x0 + c * GX - s * GY
        y = y0 + s * GX + c * GY
        z = self.height_at(x, y)
        if noise > 0:
            z = z + rng.normal(0, noise, z.shape)
        valid = z < z0  # a sensor inside a building sees nothing
        points = np.stack([x, y, np.where(valid, z, np.inf)], -1).astype(np.float32)
        return points, valid

    def render(self, cam: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
        """RGB (H, W, 3) uint8 and depth (H, W) float32, the distance to the image plane [m] (inf = sky)."""
        rays = self._camera_rays(cam)
        rows = math.ceil(cam.height / 4)
        bands = [rays[i : i + rows] for i in range(0, cam.height, rows)]
        parts = list(self._pool.map(lambda band: self._render_band(cam, band), bands))
        return np.concatenate([rgb for rgb, _ in parts]), np.concatenate([depth for _, depth in parts])

    def _camera_rays(self, cam: PinholeCamera) -> np.ndarray:
        """Ray (x, y, 1) of every pixel in the camera frame."""
        key = (cam.width, cam.height, cam.pixel_center, *cam.K.ravel())
        if key not in self._ray_cache:
            u, v = np.meshgrid(np.arange(cam.width) + cam.pixel_center, np.arange(cam.height) + cam.pixel_center)
            pixels = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
            rays = (pixels @ cam.K_inv.T).reshape(cam.height, cam.width, 3).astype(np.float32)
            self._ray_cache[key] = rays
        return self._ray_cache[key]

    def _render_band(self, cam: PinholeCamera, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        origin = cam.t.astype(np.float32)
        directions = rays @ cam.R.astype(np.float32).T  # world; 1 along the optical axis, so ray length = depth
        depth = self._first_hit(origin, directions)
        return self._colors(origin, directions, depth), depth

    def _texels(self, origin: np.ndarray, directions: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Position in the height map and the texture of the points at ``t`` on the rays, for ``_lookup``."""
        g = self.grid
        per_metre = 1.0 / g.resolution
        mx = (origin[0] + t * directions[..., 0]) * per_metre + (-g.x_min / g.resolution - 0.5)
        my = (origin[1] + t * directions[..., 1]) * per_metre + (-g.y_min / g.resolution - 0.5)
        return mx.astype(np.float32), my.astype(np.float32)

    def _first_hit(self, origin: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """Where each ray first goes below the terrain (inf = never): steps along the ray, then halves the last one."""
        dz = directions[..., 2]
        down = dz < -1e-6
        safe_dz = np.where(down, dz, -1.0).astype(np.float32)
        t0 = np.maximum((self.hmax + 0.05 - origin[2]) / safe_dz, 0.0).astype(np.float32)
        t1 = np.where(down, ((self.hmin - 0.05 - origin[2]) / safe_dz).astype(np.float32), t0)
        length_xy = (t1 - t0) * np.hypot(directions[..., 0], directions[..., 1])
        n = int(np.clip(math.ceil(float(length_xy.max()) / 0.2), 2, 64))  # steps of 0.2 m over the ground

        def is_below(t):
            return origin[2] + t * dz <= _lookup(self.height, *self._texels(origin, directions, t))

        lo, hi = t0, np.full_like(t0, np.inf)  # the last point above and the first one below
        active = down
        previous = t0
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * (k / n)
            below = active & is_below(t)
            lo = np.where(below, previous, lo)
            hi = np.where(below, t, hi)
            active = active & ~below
            previous = t
            if not active.any():
                break
        hit = np.isfinite(hi)
        hi = np.where(hit, hi, lo)
        for _ in range(6):
            middle = 0.5 * (lo + hi)
            below = is_below(middle)
            hi = np.where(hit & below, middle, hi)
            lo = np.where(hit & ~below, middle, lo)
        return np.where(hit, hi, np.inf).astype(np.float32)

    def _colors(self, origin: np.ndarray, directions: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Colour of the terrain where the rays hit it."""
        hit = np.isfinite(depth)
        t = np.where(hit, depth, 0.0)
        mx, my = self._texels(origin, directions, t)
        rgb = _lookup(self.texture, mx, my)

        # At walls and roof edges interpolation would mix, say, a red car and green grass into yellow. There the ray
        # gets the colour of one neighbouring cell: the highest if it hit the upper half of the step, else the lowest.
        ny, nx = self.height.shape
        ix = np.clip(np.floor(mx).astype(np.int32), 0, nx - 2)
        iy = np.clip(np.floor(my).astype(np.int32), 0, ny - 2)
        h = self.height
        corners = np.stack([h[iy, ix], h[iy, ix + 1], h[iy + 1, ix], h[iy + 1, ix + 1]], -1)
        high, low = corners.max(-1), corners.min(-1)
        step = hit & (high - low > 0.15)
        z = origin[2] + t * directions[..., 2]
        upper = z > 0.5 * (high + low)
        corner = np.where(upper, corners.argmax(-1), corners.argmin(-1))[step]
        color = self.texture[iy[step] + corner // 2, ix[step] + corner % 2].astype(np.float32)
        wall = (z[step] < high[step] - 0.05) & upper[step]
        color[wall] *= 0.72  # walls are darker than roofs
        rgb[step] = color.astype(np.uint8)
        rgb[~hit] = SKY_COLOR
        return rgb
