"""The state of one mission: applies the link messages to the maps, the tracker and the track of every drone."""

from __future__ import annotations

import collections
import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import PinholeCamera, compass_heading_deg, quat_to_matrix, yaw_from_quat
from .mapping import ElevationMap, GridSpec, Orthomosaic, area_tuple, intersect_rays_with_map
from .metrics import path_length
from .protocol import CAMERA, END, GT_OBJECTS, GT_TERRAIN, HELLO, MISSION, SCAN, TELEMETRY, Message
from .tracking import Geolocator, ObjectTracker

log = logging.getLogger("drone_gcs.state")

MISSION_SCOPED = frozenset({TELEMETRY, SCAN, CAMERA, END})  # messages the sender stamps with its mission_id
OCCLUSION_MARGIN = 1.0  # depth this much shorter than the distance to an object hides it, e.g. a tree crown [m]
AUTO_GRID_SIZE = 120.0  # map when data arrives before any MISSION [m]
AUTO_GRID_RESOLUTION = 0.5  # [m]
# Merge radius of the tracker [m]: crates and barrels stand close together, a forklift is large.
CLASS_RADIUS = {"person": 1.5, "vehicle": 3.0, "crate": 0.8, "barrel": 0.8, "cone": 0.8, "pallet": 1.0}


@dataclass
class GCSConfig:
    photo_mode: str = "nadir"  # orthomosaic: nadir | latest | blend
    photo_subdiv: int = 2  # photo cells per elevation cell and axis
    depth_elevation: bool = False  # also add the camera depth to the elevation map
    surface_map: bool = True  # second height map from the camera depth: the terrain and what stands on it
    merge_radius: float = 2.0  # same class within this distance is the same object [m]
    class_radius: dict = field(default_factory=CLASS_RADIUS.copy)  # the same for single classes [m]
    min_hits: int = 2  # detections that confirm an object
    min_rate: float = 0.0  # it also has to be detected in this fraction of the frames that had it in view (0 = off)
    det_ref: str = "auto"  # point of a box that is located: auto | center | bottom
    edge_margin: float = 3.0  # a box this close to the image border is a partial view: shown, not mapped [px]
    depth_min_range: float = 0.5  # nearer depth is the drone itself (legs, propellers), 0 or more [m]
    max_grid_cells: int = 4_000_000  # elevation cells (20 B each); larger missions get larger cells
    max_photo_cells: int = 16_000_000


@dataclass
class CameraFrame:
    drone_id: int
    t: float
    frame_id: int
    rgb: np.ndarray
    depth: np.ndarray | None
    cam: PinholeCamera
    name: str = "cam0"
    gt_boxes: list | None = None  # boxes rendered by the simulator, for --detector gt
    detections: list | None = None  # [(Detection, position from Geolocator.locate)] once the detector has run
    det_ms: float = 0.0


@dataclass
class DroneState:
    """Latest telemetry, flown trail and camera frames of one drone."""

    drone_id: int
    trail: list = field(default_factory=list)  # (t, x, y, z)
    t: float | None = None
    pos: np.ndarray | None = None
    quat: np.ndarray | None = None
    vel: np.ndarray | None = None
    yaw: float = 0.0
    wp_index: int | None = None
    carrot: np.ndarray | None = None  # the point it is flying to [m]
    phase: str = ""  # mission phase the drone reports (take-off, survey, ...)
    landed_t: float | None = None  # simulator time of the touchdown
    camera: CameraFrame | None = None
    det_frame: CameraFrame | None = None  # latest frame with detections
    scan_ground: float = float("nan")  # median z of the latest scan
    cam_times: collections.deque = field(default_factory=lambda: collections.deque(maxlen=20))
    _trail_array: np.ndarray | None = None

    @property
    def heading_deg(self) -> float:
        """Compass heading (0 = north, clockwise)."""
        return compass_heading_deg(self.yaw)

    @property
    def speed_h(self) -> float:
        """Horizontal speed [m/s], NaN while unknown."""
        return float(math.hypot(self.vel[0], self.vel[1])) if self.vel is not None else float("nan")

    @property
    def speed_v(self) -> float:
        """Climb rate [m/s], NaN while unknown."""
        return float(self.vel[2]) if self.vel is not None else float("nan")

    @property
    def cam_fps(self) -> float:
        """Camera frame rate over the last 20 frames."""
        if len(self.cam_times) < 2:
            return 0.0
        dt = self.cam_times[-1] - self.cam_times[0]
        return (len(self.cam_times) - 1) / dt if dt > 0 else 0.0

    def trail_array(self) -> np.ndarray:
        """The trail as an (N, 4) array."""
        if self._trail_array is None or len(self._trail_array) != len(self.trail):
            self._trail_array = np.asarray(self.trail, dtype=np.float64).reshape(-1, 4)
        return self._trail_array


@dataclass
class TerrainTruth:
    """True terrain heights from the simulator, only used to score the elevation map."""

    heights: np.ndarray  # (ny, nx) [m], NaN = unknown
    grid: GridSpec

    @classmethod
    def from_message(cls, msg: Message) -> TerrainTruth:
        h = np.asarray(msg.arrays["heights"], dtype=np.float32)
        f = msg.fields
        grid = GridSpec(float(f["x_min"]), float(f["y_min"]), float(f["resolution"]), h.shape[1], h.shape[0])
        return cls(h, grid)

    def on_grid(self, grid: GridSpec) -> np.ndarray:
        """Heights at the cell centres of another grid (nearest cell, NaN outside)."""
        xs, ys = np.meshgrid(*grid.cell_centers())
        ix, iy, ok = self.grid.cell_index(xs, ys)
        out = np.full(grid.shape, np.nan, np.float32)
        out[ok] = self.heights[iy[ok], ix[ok]]
        return out


class GCSState:
    """Everything the dashboard shows and the report writes."""

    def __init__(self, cfg: GCSConfig | None = None):
        self.cfg = cfg or GCSConfig()
        self.mission: dict | None = None
        self.missions_seen = 0
        self.planned_path: np.ndarray | None = None
        self.home: np.ndarray | None = None  # landing pad
        self.ground_z = 0.0
        self.z_range: tuple | None = None
        self.ended = False
        self.end_reason = ""
        self.end_fields: dict = {}
        self.end_wall: float | None = None

        # The maps, created by setup_grid().
        self.area: tuple | None = None
        self.auto_grid = False
        self.grid: GridSpec | None = None
        self.photo_grid: GridSpec | None = None
        self.area_mask: np.ndarray | None = None
        self.area_mask_photo: np.ndarray | None = None
        self.elevation: ElevationMap | None = None
        self.surface: ElevationMap | None = None
        self.mosaic: Orthomosaic | None = None
        self.geolocator: Geolocator | None = None

        self.drones: dict[int, DroneState] = {}
        self.tracker = ObjectTracker(self.cfg.merge_radius, self.cfg.min_hits, self.cfg.class_radius, self.cfg.min_rate)
        self.gt_objects: list[dict] | None = None
        self.gt_terrain: TerrainTruth | None = None
        self.t_first: float | None = None
        self.t_now: float | None = None
        self.trajectory: list[tuple] = []  # rows of trajectory.csv
        self.coverage_timeline: list[tuple] = []  # (t, elevation coverage, photo coverage, confirmed objects)
        self._coverage = (None, 0.0, 0.0)  # (map versions, elevation coverage, photo coverage)

        self.senders: dict[int, dict] = {}
        self.counts: collections.Counter = collections.Counter()  # messages per type
        self.stale: collections.Counter = collections.Counter()  # ignored messages per foreign mission_id
        self.errors: collections.Counter = collections.Counter()
        self.last_error = ""
        self.events: collections.deque = collections.deque(maxlen=6)  # (wall time, text)

    def event(self, text: str) -> None:
        """Log a line and show it on the dashboard."""
        self.events.append((time.time(), text))
        log.info(text)

    @property
    def has_data(self) -> bool:
        return bool(self.counts[TELEMETRY] or self.counts[SCAN] or self.counts[CAMERA])

    @property
    def mission_time(self) -> float:
        """Simulator time since the first message [s]."""
        if self.t_first is None or self.t_now is None:
            return 0.0
        return max(0.0, self.t_now - self.t_first)

    def drone(self, drone_id: int) -> DroneState:
        if drone_id not in self.drones:
            self.drones[drone_id] = DroneState(drone_id)
        return self.drones[drone_id]

    def _touch_time(self, t: float | None) -> None:
        if t is None:
            return
        if self.t_first is None:
            self.t_first = t
        self.t_now = t if self.t_now is None else max(self.t_now, t)

    def setup_grid(
        self,
        area: dict | tuple,
        resolution: float,
        padding: float | None = None,
        photo_resolution: float | None = None,
    ) -> None:
        """Create empty maps with cells of ``resolution`` [m]: the area plus ``padding`` on every side."""
        cfg = self.cfg
        x0, x1, y0, y1 = self.area = area_tuple(area)
        if padding is None:  # room for the turns outside the survey area
            padding = max(4.0, 0.15 * max(x1 - x0, y1 - y0))
        padding = max(0.0, float(padding))
        requested = float(resolution)
        resolution = self._capped_resolution(x1 - x0, y1 - y0, padding, requested)
        if resolution != requested:
            cap = cfg.max_grid_cells
            self.event(f"map too large at {requested:g} m: using {resolution:g} m cells (max {cap:,} cells)")
        # Whole cells of padding put the cell centres on the lattice x0 + k * resolution. Survey paths and ray grids are
        # mostly on round numbers too, so the rays hit the middle of the cells. On an edge a small wobble would move
        # the hits between two cells.
        padding = math.ceil(padding / resolution - 1e-9) * resolution
        h = 0.5 * resolution
        self.grid = GridSpec.from_bounds(
            x0 - padding - h, x1 + padding + h, y0 - padding - h, y1 + padding + h, resolution
        )
        k = max(1, int(cfg.photo_subdiv))
        if photo_resolution:
            k = max(1, int(round(resolution / photo_resolution)))
        while self.grid.size * k * k > cfg.max_photo_cells and k > 1:
            k -= 1
        self.photo_grid = self.grid.subdivided(k)
        self.area_mask = self.grid.area_mask(self.area)
        self.area_mask_photo = self.photo_grid.area_mask(self.area)
        self.elevation = ElevationMap(self.grid)
        self.surface = ElevationMap(self.grid) if cfg.surface_map else None
        self.mosaic = Orthomosaic(self.photo_grid, cfg.photo_mode)
        self.geolocator = Geolocator(self.elevation, self.ground_z, cfg.det_ref, cfg.depth_min_range)

    def _capped_resolution(self, width: float, height: float, padding: float, resolution: float) -> float:
        """The resolution, or the smallest whole multiple of it that keeps the grid under ``max_grid_cells``."""
        for k in range(1, 1024):
            r = resolution * k
            p = math.ceil(padding / r - 1e-9) * r
            nx = math.ceil((width + 2 * p) / r - 1e-9) + 1
            ny = math.ceil((height + 2 * p) / r - 1e-9) + 1
            if nx * ny <= self.cfg.max_grid_cells:
                return r
        return resolution * 1024

    def _ensure_grid(self, x: float, y: float) -> None:
        """Without a MISSION: a map around the first data."""
        if self.grid is not None:
            return
        h = AUTO_GRID_SIZE / 2
        self.auto_grid = True
        self.setup_grid((x - h, x + h, y - h, y + h), AUTO_GRID_RESOLUTION, padding=0.0)
        self.event(f"no MISSION yet: auto map {2 * h:.0f} m around ({x:.1f}, {y:.1f})")

    def _is_stale(self, msg: Message) -> bool:
        """The message belongs to another mission, such as another drone's stream that is still catching up."""
        if msg.type not in MISSION_SCOPED or self.mission is None:
            return False
        mid = msg.fields.get("mission_id")
        return mid is not None and str(mid) != str(self.mission.get("mission_id"))

    def apply(self, msg: Message) -> CameraFrame | None:
        """Apply one message. Returns the frame of a CAMERA message, for the detector."""
        if self._is_stale(msg):
            mid = str(msg.fields.get("mission_id"))
            self.stale[mid] += 1
            if self.stale[mid] == 1:
                self.event(f"ignoring {msg.type} of mission '{mid}' (current: '{self.mission.get('mission_id')}')")
            return None
        self.counts[msg.type] += 1
        handler = {
            HELLO: self._on_hello,
            MISSION: self._on_mission,
            TELEMETRY: self._on_telemetry,
            SCAN: self._on_scan,
            CAMERA: self._on_camera,
            GT_OBJECTS: self._on_gt_objects,
            GT_TERRAIN: self._on_gt_terrain,
            END: self._on_end,
        }.get(msg.type)
        if handler is None:
            self.errors["unknown_type"] += 1
            return None
        try:
            return handler(msg)
        except Exception as e:  # noqa: BLE001  (a bad message must not stop the station)
            self.errors[msg.type] += 1
            self.last_error = f"{msg.type}: {type(e).__name__}: {e}"
            log.exception("failed to apply %s", msg.type)
            return None

    def _on_hello(self, msg: Message) -> None:
        self.senders[msg.conn_id] = dict(msg.fields)
        self.event(f"link: '{msg.fields.get('name', msg.sender)}' connected")

    def _on_mission(self, msg: Message) -> None:
        f = msg.fields
        if self.mission is not None and f.get("mission_id") == self.mission.get("mission_id"):
            return  # sent again after a reconnect
        # An END seen so far belonged to an earlier mission, and so did the clock. The app has archived that mission if
        # it had data.
        self.ended, self.end_reason, self.end_wall = False, "", None
        if not self.has_data:
            self.t_first = self.t_now = None
        self.missions_seen += 1
        self.mission = dict(f)
        if msg.drone_id is not None:
            self.mission["drone_id"] = msg.drone_id
        self.ground_z = float(f.get("ground_z", 0.0) or 0.0)
        home = f.get("home")
        self.home = np.asarray(home, dtype=np.float64).reshape(3) if home is not None else None
        z_range = f.get("z_range")
        self.z_range = (float(z_range[0]), float(z_range[1])) if z_range else None
        path = msg.arrays.get("planned_path", f.get("planned_path"))
        self.planned_path = np.asarray(path, dtype=np.float64).reshape(-1, 3) if path is not None else None
        self.auto_grid = False
        self.setup_grid(f["area"], float(f["resolution"]), f.get("padding"), f.get("photo_resolution"))
        g = self.grid
        x0, x1, y0, y1 = self.area
        self.event(
            f"MISSION '{f.get('name', '?')}': {x1 - x0:.0f}x{y1 - y0:.0f} m, map {g.nx}x{g.ny} @ {g.resolution:g} m"
        )

    def _on_telemetry(self, msg: Message) -> None:
        f = msg.fields
        d = self.drone(msg.drone_id)
        d.t = msg.t
        d.pos = pos = np.asarray(f["pos"], dtype=np.float64)
        d.quat = np.asarray(f["quat"], dtype=np.float64)
        d.yaw = yaw_from_quat(d.quat)
        d.vel = np.asarray(f["vel"], dtype=np.float64) if f.get("vel") is not None else None
        d.carrot = np.asarray(f["carrot"], dtype=np.float64) if f.get("carrot") is not None else None
        d.wp_index = f.get("wp_index")
        d.phase = str(f.get("phase") or "")
        if d.phase == "landed" and d.landed_t is None:
            d.landed_t = msg.t
        self._touch_time(msg.t)
        self._ensure_grid(pos[0], pos[1])
        t = msg.t if msg.t is not None else 0.0
        last_t, last_x, last_y, _ = d.trail[-1] if d.trail else (-math.inf, 0.0, 0.0, 0.0)
        if t - last_t > 1.0 or (pos[0] - last_x) ** 2 + (pos[1] - last_y) ** 2 > 0.01:  # every second or 10 cm
            d.trail.append((t, pos[0], pos[1], pos[2]))
        vel = d.vel if d.vel is not None else (np.nan, np.nan, np.nan)
        carrot = d.carrot if d.carrot is not None else (np.nan, np.nan, np.nan)
        wp_index = int(d.wp_index) if d.wp_index is not None else -1
        self.trajectory.append((msg.drone_id, t, *pos, *d.quat, *vel, wp_index, *carrot, self.agl(d)))

    def _on_scan(self, msg: Message) -> None:
        points = msg.arrays.get("points")
        if points is None:
            return
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        self._touch_time(msg.t)
        finite = points[np.isfinite(points).all(axis=1)]
        if not len(finite):
            return
        if self.grid is None:
            centre = finite.mean(axis=0)
            self._ensure_grid(float(centre[0]), float(centre[1]))
        self.elevation.add_points(points, msg.arrays.get("valid"))
        self.drone(msg.drone_id).scan_ground = float(np.median(finite[:, 2]))
        self._record_coverage()

    def _on_camera(self, msg: Message) -> CameraFrame | None:
        f = msg.fields
        rgb = msg.arrays.get("rgb")
        if rgb is None:
            return None
        width, height = f.get("width", rgb.shape[1]), f.get("height", rgb.shape[0])
        rotation = quat_to_matrix(f["quat"])
        cam = PinholeCamera(f["K"], width, height, rotation, f["pos"], f.get("pixel_center", 0.5))
        depth = msg.arrays.get("depth")
        self._touch_time(msg.t)
        self._ensure_grid(cam.t[0], cam.t[1])
        _, points = self.mosaic.add_camera_frame(
            cam, rgb, depth, self.elevation, self.ground_level(), self.cfg.depth_min_range
        )
        if depth is not None and len(points):
            if self.cfg.depth_elevation:
                self.elevation.add_points(points)
            if self.surface is not None:
                self.surface.add_points(points)
        frame = CameraFrame(
            drone_id=msg.drone_id,
            t=msg.t or 0.0,
            frame_id=int(f.get("frame_id", self.counts[CAMERA])),
            rgb=rgb,
            depth=depth,
            cam=cam,
            name=str(f.get("camera", "cam0")),
            gt_boxes=f.get("gt_boxes"),
        )
        d = self.drone(msg.drone_id)
        d.camera = frame
        d.cam_times.append(time.monotonic())
        self._record_coverage()
        return frame

    def _on_gt_objects(self, msg: Message) -> None:
        self.gt_objects = list(msg.fields.get("objects", []))
        self.event(f"ground truth: {len(self.gt_objects)} objects (evaluation only)")

    def _on_gt_terrain(self, msg: Message) -> None:
        self.gt_terrain = TerrainTruth.from_message(msg)
        g = self.gt_terrain.grid
        self.event(f"ground truth: terrain {g.nx}x{g.ny} @ {g.resolution:g} m (evaluation only)")

    def _on_end(self, msg: Message) -> None:
        self._touch_time(msg.t)
        if self.ended:
            return
        self.ended = True
        self.end_reason = str(msg.fields.get("reason", ""))
        self.end_fields = dict(msg.fields)
        self.end_wall = time.time()
        self.event(f"END received ({self.end_reason})")

    def apply_detections(self, frame: CameraFrame, detections: list, ms: float) -> None:
        """Locate the detections of a frame and give them to the tracker. ``ms`` is the detector's time."""
        if self.geolocator is None:
            return
        self.geolocator.ground_z = self.ground_level()
        frame.detections = []
        batch = []
        for det in detections:
            geo = self.geolocator.locate(det.box, frame.cam, frame.depth)
            geo["truncated"] = self.cfg.edge_margin > 0 and not self._inside_margin(frame.cam, *det.box)
            frame.detections.append((det, geo))
            if geo["ok"] and not geo["truncated"]:
                batch.append(
                    {
                        "cls": det.cls,
                        "xyz": geo["xyz"],
                        "conf": det.conf,
                        "t": frame.t,
                        "box": det.box,
                        "drone_id": frame.drone_id,
                    }
                )
        in_view = self.objects_in_view(frame)
        touched = self.tracker.update(batch)
        self.tracker.count_views(in_view | {ob.id for ob in touched})
        frame.det_ms = ms
        self.drone(frame.drone_id).det_frame = frame

    def _inside_margin(self, cam: PinholeCamera, x1: float, y1: float, x2: float, y2: float) -> bool:
        m = self.cfg.edge_margin
        return x1 >= m and y1 >= m and x2 <= cam.width - m and y2 <= cam.height - m

    def objects_in_view(self, frame: CameraFrame) -> set[int]:
        """Ids of the tracked objects this frame should show.

        The expected box has the size of the object's last one and is placed at its projected position. It has to be
        inside the edge margin, because a partial view is not mapped and so is no missed detection either.
        """
        objects = self.tracker.objects
        if not objects or self.geolocator is None:
            return set()
        cam = frame.cam
        # parts of the box above and below the point that Geolocator.locate() uses
        above, below = (0.5, 0.5) if self.geolocator.reference(cam) == "center" else (0.95, 0.05)
        u, v, distance = cam.project([ob.pos for ob in objects])
        ids = set()
        for i, ob in enumerate(objects):
            if distance[i] <= 0:  # behind the camera
                continue
            x, y = float(u[i]) + 0.5, float(v[i]) + 0.5  # pixel index -> continuous, like the boxes
            x1, y1, x2, y2 = ob.last_box if ob.last_box is not None else (0.0, 0.0, 0.0, 0.0)
            half_w, h = 0.5 * (x2 - x1), y2 - y1
            if not self._inside_margin(cam, x - half_w, y - above * h, x + half_w, y + below * h):
                continue
            if frame.depth is not None:
                depth = float(frame.depth[min(int(y), cam.height - 1), min(int(x), cam.width - 1)])
                if 0 < depth < distance[i] - OCCLUSION_MARGIN:  # invalid depth (0, NaN, inf) hides nothing
                    continue
            ids.add(ob.id)
        return ids

    def ground_level(self) -> float:
        """Median height of the map so far, or the mission's ``ground_z`` while it is empty."""
        return self.elevation.ground_estimate(self.ground_z) if self.elevation is not None else self.ground_z

    def agl(self, d: DroneState) -> float:
        """Height of a drone above the ground: the map below it, else the latest scan, else ``ground_z``."""
        if d.pos is None:
            return float("nan")
        ground = float("nan")
        if self.elevation is not None:
            ground = self.elevation.height_at(d.pos[0], d.pos[1], radius=0.5)
        if not math.isfinite(ground):
            ground = d.scan_ground
        if not math.isfinite(ground):
            ground = self.ground_z
        return float(d.pos[2] - ground)

    def coverage(self) -> tuple[float, float]:
        """Fractions of the mission area that are scanned and photographed."""
        if self.elevation is None:
            return 0.0, 0.0
        versions = (self.elevation.version, self.mosaic.version)
        if self._coverage[0] != versions:
            scanned = self.elevation.coverage(self.area_mask)
            self._coverage = (versions, scanned, self.mosaic.coverage(self.area_mask_photo))
        return self._coverage[1:]

    def _record_coverage(self) -> None:
        t = self.t_now if self.t_now is not None else 0.0
        if self.coverage_timeline and t - self.coverage_timeline[-1][0] < 0.25:
            return
        self.coverage_timeline.append((t, *self.coverage(), len(self.tracker.confirmed())))

    def flown_length(self) -> float:
        """Distance flown by all drones [m]."""
        return sum((path_length(d.trail_array()[:, 1:4]) for d in self.drones.values()), 0.0)

    def footprint(self, frame: CameraFrame) -> np.ndarray | None:
        """Ground points (4, 3) at the corners of a frame, or None when a corner is above the horizon."""
        P, ok = intersect_rays_with_map(
            frame.cam.t, frame.cam.rays(*frame.cam.corner_pixels()), self.elevation, self.ground_level()
        )
        return P if ok.all() else None
