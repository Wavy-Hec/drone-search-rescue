"""The ground station's window: camera picture, object table, map and flight data on one canvas (OpenCV, BGR)."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .drawing import LABEL_BG, OUTLINE, PAL, Box, class_color, pick_spot
from .map_renderer import MapRenderer
from .state import CameraFrame, DroneState, GCSState
from .text import TextRenderer

LAYERS = ("elevation", "photo", "coverage")  # of the map
STATS = ("mean", "max")  # what the elevation layer shows

MARGIN = 12
TOP_BAR_H = 44
HUD_H = 78
HEADER_H = 26
SCREEN_OFF = (24, 20, 20)

OBJECT_COLUMNS = {  # name -> offset from the left edge of the table [px]
    "ID": 10,
    "CLASS": 46,
    "CONF": 150,
    "HITS": 208,
    "X [m]": 262,
    "Y [m]": 338,
    "Z [m]": 414,
    "SEEN [s]": 486,
    "SPREAD": 566,
}


def fmt_time(seconds: float) -> str:
    """``mm:ss.s``"""
    minutes, seconds = divmod(max(0.0, float(seconds)), 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


class Dashboard:
    """Draws the whole canvas. The panels ``r_cam``, ``r_obj``, ``r_map`` and ``r_hud`` are (x, y, w, h) [px]."""

    def __init__(self, size: tuple[int, int] = (1600, 900)):
        self.W, self.H = size
        self.text = TextRenderer()
        self.maps = MapRenderer(self.text)
        cam_w = int(min(640, 0.42 * (self.W - 3 * MARGIN)))
        cam_h = HEADER_H + int(cam_w * 3 / 4)
        top = TOP_BAR_H + MARGIN // 2
        hud_y = self.H - HUD_H - MARGIN // 2
        obj_y = top + cam_h + MARGIN
        map_x = 2 * MARGIN + cam_w
        self.r_cam = (MARGIN, top, cam_w, cam_h)
        self._screen = (MARGIN + 1, top + HEADER_H + 1, cam_w - 1, cam_h - HEADER_H - 1)  # r_cam below its title
        self.r_obj = (MARGIN, obj_y, cam_w, hud_y - MARGIN - obj_y)
        self.r_map = (map_x, top, self.W - map_x - MARGIN, hud_y - MARGIN - top)
        self.r_hud = (MARGIN, hud_y, self.W - 2 * MARGIN, HUD_H)
        self._background = self._draw_background()

    def _draw_background(self) -> np.ndarray:
        img = np.empty((self.H, self.W, 3), np.uint8)
        img[:] = PAL["bg"]
        cv2.rectangle(img, (0, 0), (self.W, TOP_BAR_H), PAL["panel"], -1)
        cv2.line(img, (0, TOP_BAR_H), (self.W, TOP_BAR_H), PAL["border"], 1)
        for x, y, w, h in (self.r_cam, self.r_obj, self.r_map, self.r_hud):
            cv2.rectangle(img, (x, y), (x + w, y + h), PAL["panel"], -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), PAL["border"], 1)
        for x, y, w, _ in (self.r_cam, self.r_obj, self.r_map):
            cv2.rectangle(img, (x + 1, y + 1), (x + w - 1, y + HEADER_H - 1), PAL["panel2"], -1)
            cv2.line(img, (x, y + HEADER_H), (x + w, y + HEADER_H), PAL["border"], 1)
        return img

    def render(self, state: GCSState, ui: dict) -> np.ndarray:
        """The canvas for ``state`` and the UI state of :meth:`drone_gcs.app.GCSApp.ui_dict`."""
        img = self._background.copy()
        drone = state.drones.get(ui["active_drone"])
        self._top_bar(img, state, ui)
        if drone is not None and (drone.phase == "landed" or (state.ended and state.end_reason == "landed")):
            self._landed_card(img, state, drone)
        else:
            self._camera(img, drone, ui["detector_on"])
        self._objects(img, state, ui["detector"]["name"])
        self._map(img, state, ui)
        self._hud(img, state, drone, ui)
        return img

    def _header(self, img: np.ndarray, panel: Box, text: str) -> int:
        """Write a panel's title. Returns the column where it ends."""
        return self.text.put(img, text, panel[0] + 10, panel[1] + 13, 13, PAL["fg"], "medium", anchor="lm")[2]

    def _top_bar(self, img: np.ndarray, state: GCSState, ui: dict) -> None:
        put, y = self.text.put, TOP_BAR_H // 2
        x = put(img, "DRONE GCS", 16, y, 20, PAL["cyan"], "bold", anchor="lm")[2] + 16
        name = (state.mission or {}).get("name", "no mission")
        x = put(img, f"mission  {name}", max(x, 140), y, 15, PAL["fg"], "medium", anchor="lm")[2] + 18

        link = ui["link"]
        if state.ended:
            status, color = f"MISSION END ({state.end_reason or 'end'})", PAL["blue"]
        elif link["connected"]:
            status, color = "LINK LIVE", PAL["green"]
        elif state.has_data:
            status, color = "LINK LOST", PAL["red"]
        else:
            status, color = "WAITING FOR SIM", PAL["yellow"]
        w, _ = self.text.size(status, 13, "bold")
        cv2.rectangle(img, (x, 11), (x + w + 26, 33), color, -1)
        cv2.circle(img, (x + 11, y), 4, PAL["bg"], -1, cv2.LINE_AA)
        put(img, status, x + 20, y, 13, PAL["bg"], "bold", anchor="lm")
        put(img, link["label"], x + w + 40, y, 12, PAL["dim"], "mono", anchor="lm")

        x = self.W - 16
        x = put(img, time.strftime("%H:%M:%S"), x, y, 15, PAL["fg"], "mono", anchor="rm")[0] - 18
        keys = "m layer   e stat   g truth   c camera   s shot   q quit"
        x = put(img, keys, x, y, 12, PAL["dim"], anchor="rm")[0] - 18
        if ui["recording"]:
            minutes = fmt_time(ui["rec_seconds"])[:-2]
            x = put(img, f"REC {minutes}", x, y, 13, PAL["red"], "bold", anchor="rm")[0]
            if int(time.time() * 2) % 2 == 0:  # blinks
                cv2.circle(img, (x - 10, y), 5, PAL["red"], -1, cv2.LINE_AA)

    def _camera(self, img: np.ndarray, drone: DroneState | None, detector_on: bool) -> None:
        x, y, w, h = self._screen
        frame = drone.camera if drone is not None else None
        detected = drone.det_frame if drone is not None and detector_on else None
        if detected is not None and (frame is None or frame.t - detected.t < 1.0):
            frame = detected  # with its boxes, unless the detector is a second or more behind
        if frame is None:
            self._header(img, self.r_cam, "CAMERA")
            img[y : y + h, x : x + w] = SCREEN_OFF
            self.text.put(img, "NO VIDEO", x + w // 2, y + h // 2, 22, PAL["dim"], "bold", anchor="mm")
            return
        height, width = frame.rgb.shape[:2]
        title = f"CAMERA   drone {frame.drone_id}  {frame.name}  {width}x{height}  {drone.cam_fps:4.1f} fps"
        self._header(img, self.r_cam, f"{title}   nadir {frame.cam.nadir_angle_deg():4.1f}°")

        room_w, room_h = w, h
        scale = min(room_w / width, room_h / height)
        w, h = round(width * scale), round(height * scale)
        left, top = x + (room_w - w) // 2, y + (room_h - h) // 2
        img[y : y + room_h, x : x + room_w] = SCREEN_OFF
        picture = img[top : top + h, left : left + w]
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        picture[:] = cv2.resize(np.ascontiguousarray(frame.rgb[..., ::-1]), (w, h), interpolation=interpolation)

        cx, cy = w // 2, h // 2
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):  # cross-hair with an open middle
            inner, outer = (cx + 5 * dx, cy + 5 * dy), (cx + 14 * dx, cy + 14 * dy)
            cv2.line(picture, inner, outer, PAL["white"], 1, cv2.LINE_AA)
        self._detections(picture, frame, scale)
        info = f"t {frame.t:7.2f} s   frame {frame.frame_id}   cam z {frame.cam.t[2]:5.1f} m"
        if frame.depth is None:
            info += "   (no depth)"
        self.text.put(picture, info, 8, h - 8, 12, PAL["white"], "mono", anchor="lb", bg=LABEL_BG, bg_alpha=0.55)

    def _detections(self, img: np.ndarray, frame: CameraFrame, scale: float) -> None:
        """The boxes, then their labels and map positions, where they hide no other label."""
        put, size = self.text.put, self.text.size
        found = [(det, geo, [round(v * scale) for v in det.box]) for det, geo in frame.detections or []]
        for det, geo, (x1, y1, x2, y2) in found:
            cv2.rectangle(img, (x1, y1), (x2, y2), OUTLINE, 4, cv2.LINE_AA)
            thickness = 1 if geo.get("truncated") else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), class_color(det.cls), thickness, cv2.LINE_AA)
        height, width = img.shape[:2]
        taken: list[Box] = []
        for det, geo, (x1, y1, _, y2) in found:
            label, position = f"{det.cls} {det.conf:.2f}", ""
            if geo.get("truncated"):
                label += " (edge)"
            elif geo.get("ok"):
                position = f"({geo['xyz'][0]:.1f}, {geo['xyz'][1]:.1f})"
            w, h = size(label, 13, "bold")
            x = int(np.clip(x1, 1, max(1, width - w - 8)))
            # rows of the label and of the position: label above the box, below it, or inside its top
            rows = ((y1 - h - 2, y2 + 3), (y2 + 2, y2 + h + 6), (y1 + 3, y2 + 3))
            options = [[(x - 1, row, x + w + 7, row + h + 2)] for row, _ in rows]
            if position:
                pos_w, pos_h = size(position, 11, "mono")
                for boxes, (_, row) in zip(options, rows, strict=True):
                    boxes.append((x, row - 1, x + pos_w + 4, row + pos_h + 1))
            best = pick_spot(options, taken, (width, height))
            taken += options[best]
            label_y, position_y = rows[best]
            color = class_color(det.cls)
            text_color = PAL["black"] if sum(color) > 380 else PAL["white"]
            cv2.rectangle(img, (x - 1, label_y), (x + w + 6, label_y + h + 1), color, -1)
            put(img, label, x + 3, label_y, 13, text_color, "bold")
            if position:
                put(img, position, x + 2, position_y, 11, PAL["white"], "mono", bg=LABEL_BG, pad=2, bg_alpha=0.6)

    def _landed_card(self, img: np.ndarray, state: GCSState, drone: DroneState) -> None:
        """In place of the camera, which sees only noise a hand's width above the pad: where and when it landed."""
        put = self.text.put
        self._header(img, self.r_cam, f"CAMERA   drone {drone.drone_id}   motors off")
        x, y, w, h = self._screen
        img[y : y + h, x : x + w] = SCREEN_OFF
        cx, cy = x + w // 2, y + h // 2
        cv2.circle(img, (cx, cy - 62), 42, PAL["green"], 3, cv2.LINE_AA)
        put(img, "H", cx, cy - 62, 44, PAL["green"], "bold", anchor="mm")
        put(img, "LANDED", cx, cy + 14, 40, PAL["green"], "bold", anchor="mm")
        if state.home is not None and drone.pos is not None:
            off = math.hypot(drone.pos[0] - state.home[0], drone.pos[1] - state.home[1])
            distance = f"{1000 * off:.0f} mm" if off < 0.1 else f"{off:.2f} m"
            text = f"{distance} from the centre of the landing pad"
            put(img, text, cx, cy + 58, 16, PAL["fg"], "medium", anchor="mm")
        touchdown = drone.landed_t
        if touchdown is None:
            touchdown = (state.end_fields.get("stats") or {}).get("touchdown_t")
        if touchdown is not None and state.t_first is not None:
            text = f"touchdown T+{fmt_time(touchdown - state.t_first)}   {state.flown_length():.0f} m flown"
            put(img, text, cx, cy + 86, 13, PAL["dim"], "medium", anchor="mm")

    def _objects(self, img: np.ndarray, state: GCSState, detector_name: str) -> None:
        """Table of the found objects: confirmed before tentative, people first."""
        put = self.text.put
        x, y, w, h = self.r_obj
        tracker = state.tracker
        n_confirmed = len(tracker.confirmed())
        n_tentative = len(tracker.objects) - n_confirmed
        title = f"DETECTED OBJECTS   {n_confirmed} confirmed   {n_tentative} tentative"
        title_end = self._header(img, self.r_obj, title)
        detector_name = self._fit(detector_name, x + w - 30 - title_end, 12)
        put(img, detector_name, x + w - 10, y + 13, 12, PAL["dim"], anchor="rm")
        row_h, row_y = 17, y + 53
        n_rows = (h - 57) // row_h
        if n_rows < 1:  # a low window has room for the title only
            return
        columns = {name: offset for name, offset in OBJECT_COLUMNS.items() if offset + 60 <= w}  # those that fit
        for name, offset in columns.items():
            put(img, name, x + offset, y + 36, 11, PAL["dim"], "medium")
        if not tracker.objects:
            put(img, "no objects yet", x + w // 2, y + (h + 40) // 2, 14, PAL["dim"], anchor="mm")
            return

        objects = sorted(tracker.objects, key=lambda o: (not tracker.is_confirmed(o), o.cls != "person", o.id))
        n_shown = len(objects) if len(objects) <= n_rows else n_rows - 1  # the last row says how many are missing
        for i, ob in enumerate(objects[:n_shown]):
            confirmed = tracker.is_confirmed(ob)
            if i % 2 == 0:
                cv2.rectangle(img, (x + 4, row_y - 2), (x + w - 4, row_y + row_h - 2), PAL["panel2"], -1)
            cv2.circle(img, (x + 36, row_y + 7), 5, class_color(ob.cls), -1 if confirmed else 1, cv2.LINE_AA)
            values = [f"{ob.id}", ob.cls, f"{ob.conf:.2f}", f"{ob.hits}"]
            values += [f"{ob.pos[0]:+7.2f}", f"{ob.pos[1]:+7.2f}", f"{ob.pos[2]:+6.2f}"]
            values += [f"{ob.first_seen:6.1f}", f"{ob.spread:4.2f}"]
            for (name, offset), value in zip(columns.items(), values, strict=False):
                font = "mono"
                if name == "CLASS":
                    offset, font = offset + 14, "sans"
                put(img, value, x + offset, row_y - 1, 13, PAL["fg"] if confirmed else PAL["dim"], font)
            row_y += row_h
        if n_shown < len(objects):
            text = f"+ {len(objects) - n_shown} more (see detections.csv at the end)"
            put(img, text, x + 46, row_y, 12, PAL["dim"])

    def _fit(self, text: str, width: int, size: int) -> str:
        """``text`` if it fits in ``width`` px, else the part before " (", else that with an ellipsis."""
        short = text.split(" (")[0]
        for candidate in (text, short):
            if self.text.size(candidate, size)[0] <= width:
                return candidate
        while short and self.text.size(short + "…", size)[0] > width:
            short = short[:-1]
        return short + "…" if short else ""

    def _map(self, img: np.ndarray, state: GCSState, ui: dict) -> None:
        x, y, w, h = self.r_map
        layer, stat = ui["layer"], ui["stat"]
        title = f"MAP   layer: {layer.upper()}"
        if layer == "elevation":
            title += f" ({stat})"
        if state.grid is not None:
            x_min, x_max, y_min, y_max = state.area
            title += f"   {x_max - x_min:.0f} x {y_max - y_min:.0f} m survey area"
        self._header(img, self.r_map, title)
        region = img[y + HEADER_H + 1 : y + h, x + 1 : x + w]
        self.maps.draw(region, state, layer, stat, ui["show_gt"], ui["active_drone"])
        if state.events:
            when, event = state.events[-1]
            if time.time() - when < 5.0:
                put = self.text.put
                put(img, event, x + 16, y + 40, 13, PAL["fg"], "medium", bg=LABEL_BG, pad=5, bg_alpha=0.75)

    def _hud(self, img: np.ndarray, state: GCSState, drone: DroneState | None, ui: dict) -> None:
        x, y, w, h = self.r_hud
        link = ui["link"]
        scanned, photographed = state.coverage()
        confirmed = state.tracker.confirmed()
        n_people = sum(ob.cls == "person" for ob in confirmed)
        cells = [
            *self._flight_cells(state, drone if drone is not None else DroneState(-1)),
            ("COVERAGE", f"{100 * scanned:5.1f} %", f"photo {100 * photographed:.1f} %"),
            ("PEOPLE FOUND", f"{n_people}", f"{len(confirmed)} objects  {state.tracker.n_detections} dets"),
            self._link_cell(link, state.ended),
            self._detector_cell(ui["detector"]),
        ]
        colors = {}
        if scanned > 0.95:
            colors["COVERAGE"] = PAL["green"]
        if n_people:
            colors["PEOPLE FOUND"] = class_color("person")
        if not link["connected"]:
            colors["LINK"] = PAL["red"] if state.has_data and not state.ended else PAL["dim"]
        if ui["detector"]["failed"]:
            colors["DETECTOR"] = PAL["red"]
        for i, (label, value, detail) in enumerate(cells):
            left = int(x + i * (w / len(cells)))
            if i:
                cv2.line(img, (left, y + 10), (left, y + h - 10), PAL["border"], 1)
            self.text.put(img, label, left + 14, y + 10, 11, PAL["dim"], "medium")
            self.text.put(img, value, left + 14, y + 26, 24, colors.get(label, PAL["fg"]), "mono_bold")
            self.text.put(img, detail, left + 14, y + h - 18, 11, PAL["dim"])

    @staticmethod
    def _flight_cells(state: GCSState, drone: DroneState) -> list[tuple[str, str, str]]:
        """Label, value and detail of the cells about the flight. An empty ``drone`` gives dashes."""
        sim_time = f"sim t {state.t_now:.1f} s" if state.t_now is not None else ""
        altitude, z, speed, climb, heading, waypoint = "--", "", "--", "", "--", "-"
        if drone.pos is not None:
            altitude, z = f"{state.agl(drone):5.1f} m", f"z {drone.pos[2]:.1f} m"
            heading = f"{drone.heading_deg:03.0f}°"
        if drone.vel is not None:
            speed, climb = f"{drone.speed_h:4.1f} m/s", f"vs {drone.speed_v:+.1f} m/s"
        if drone.wp_index is not None and state.planned_path is not None:
            waypoint = f"{int(drone.wp_index) + 1}/{len(state.planned_path)}"
        phase = f"{drone.phase}  " if drone.phase else ""
        return [
            ("MISSION TIME", f"T+{fmt_time(state.mission_time)}", sim_time),
            ("ALTITUDE AGL", altitude, z),
            ("SPEED", speed, climb),
            ("HEADING", heading, "0 = north"),
            ("WAYPOINT", waypoint, f"{phase}{state.flown_length():.0f} m flown"),
        ]

    @staticmethod
    def _detector_cell(detector: dict) -> tuple[str, str, str]:
        kind = detector["kind"]
        if not detector["on"]:
            return "DETECTOR", "off", ""
        if kind == "gt":
            return "DETECTOR", "truth", "boxes from the sim"
        if detector["failed"]:
            return "DETECTOR", f"{detector['failed']} failed", "frames, see the log"
        return "DETECTOR", f"{detector['ms']:4.0f} ms", f"{detector['fps']:.1f} fps  {kind}"

    @staticmethod
    def _link_cell(link: dict, ended: bool) -> tuple[str, str, str]:
        """The message rate. After the END, when the rate only falls to 0, the amount of data received."""
        dropped = f"drop {link['dropped']}"
        if ended:
            return "LINK", f"{link['bytes'] / 1e9:.1f} GB", f"received  {dropped}"
        return "LINK", f"{link['msg_rate']:4.0f} Hz", f"{link['byte_rate'] / 1e6:.1f} MB/s  {dropped}"


def render_report_map(state: GCSState, layer: str, size: int = 1200, stat: str = "mean", title: str = "") -> np.ndarray:
    """A map picture for the report: title, map of ``size`` x ``size`` px and legend, with the ground truth if known."""
    title_h, legend_w = 48, 200
    img = np.empty((size + title_h, size + legend_w, 3), np.uint8)
    img[:] = PAL["panel"]
    text = TextRenderer()
    text.put(img, title or layer.upper(), 16, 24, 20, PAL["fg"], "bold", anchor="lm")
    MapRenderer(text).draw(img[title_h:], state, layer, stat, show_gt=True, legend_w=legend_w, report=True)
    return img
