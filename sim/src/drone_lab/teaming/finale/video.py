"""The video of a walk: a follow camera, a HUD with a minimap, and the figures as title and end card."""

from __future__ import annotations

import math
from argparse import Namespace
from pathlib import Path

import numpy as np

from drone_lab.teaming.inputs import survey_site_bounds
from drone_lab.teaming.planner import PlanResult
from drone_lab.teaming.plots import render_minimap
from drone_lab.teaming.robots import RobotProfile
from drone_lab.video import capture_frame, find_kit_visualizer, open_mp4_writer, playback_speedup

from .log import log
from .plan import RescuePlan
from .walk_log import RobotStates, RobotWalk

VIEWER_CAMERA = "/OmniverseKit_Persp"  # what the simulator's window and the video show
SHARE_CRF = 26  # x264 quality of the copy for sharing, about 5x smaller than rescue.mp4

BLUE, GREEN, RED = (42, 120, 214), (12, 163, 12, 230), (208, 59, 59, 230)
DARK, LIGHT, CARD = (16, 16, 15), (240, 239, 236, 255), (252, 252, 251)
BODY_COLOUR, HIP_COLOUR = (0.045, 0.05, 0.06), (0.85, 0.33, 0.06)  # of the robot, as in the films drawn with three.js


def repaint_robot(usd_path: str, run_dir: Path) -> str:
    """A copy of my robot for the video, dark with orange hips. The model itself is bright green, like the grass.

    The copy is a small file that points to the model and only changes its colours.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    model = Usd.Stage.Open(usd_path)
    layer = Sdf.Layer.CreateNew(str((run_dir / "robot_colours.usda").resolve()))
    layer.subLayerPaths.append(str(Path(usd_path).resolve()))
    copy = Usd.Stage.Open(layer)
    copy.SetDefaultPrim(copy.GetPrimAtPath(model.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageUpAxis(copy, UsdGeom.GetStageUpAxis(model))
    UsdGeom.SetStageMetersPerUnit(copy, UsdGeom.GetStageMetersPerUnit(model))
    for prim in list(copy.Traverse()):
        if prim.IsInstance() and prim.GetName() == "visuals":
            prim.SetInstanceable(False)  # nothing inside an instance can be changed
    for prim in copy.Traverse():
        colour = UsdShade.Shader(prim).GetInput("diffuse_color_constant") if prim.IsA(UsdShade.Shader) else None
        if not colour or colour.Get() is None:
            continue
        red, green, _ = colour.Get()
        if green > 0.7 and red < 0.1:
            colour.Set(Gf.Vec3f(*BODY_COLOUR))
        elif "_hip/" in str(prim.GetPath()) and green > 0.4:
            colour.Set(Gf.Vec3f(*HIP_COLOUR))
    layer.Save()
    return layer.realPath


def overview_camera(route: PlanResult) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """``(eye, target)`` of a high oblique view of the whole route."""
    lo, hi = route.path_xy.min(axis=0), route.path_xy.max(axis=0)
    c = 0.5 * (lo + hi)
    size = max(float(np.max(hi - lo)), 6.0)
    z = float(np.mean(route.path_z))
    eye = (float(c[0] - 0.35 * size), float(c[1] - 0.95 * size), z + 0.75 * size)
    return eye, (float(c[0]), float(c[1]), z)


def add_ground_to_horizon(env, term) -> None:
    """Grass from the site's edge to the horizon, which the camera would otherwise show as empty background."""
    from drone_lab.sar.chase_view import isolate_chase_view, rim_points, spawn_ground_skirt
    from drone_lab.tasks.rescue.rescue_env_cfg import SITE_PRIM_PATH

    _, bounds = survey_site_bounds(env.cfg.scene.terrain.terrain_generator)
    rim_z = float(np.min(term.terrain_height(rim_points(bounds))))
    isolate_chase_view(env.sim.stage, VIEWER_CAMERA, [])
    spawn_ground_skirt(env.sim.stage, bounds, rim_z - 0.005, f"{SITE_PRIM_PATH}/Looks/ground_grass")


class FollowCam:
    """Smoothed camera behind the robot. Near the person it swings round to show the two side by side."""

    arrival_m = 3.5  # distance to the goal at which it starts to swing
    arrival_aim = 0.4  # it then aims between the robot (0) and the person (1), nearer the robot to keep it in frame

    def __init__(self, viz, scale: float):
        self.viz = viz
        # low and from the side, so that the legs can be seen
        self.back, self.side, self.up, self.ahead = 1.9 * scale, 1.5 * scale, 0.95 * scale, 0.7 * scale
        self.arrival_dist, self.arrival_up = 3.2 * scale, 1.3 * scale
        self.pos: np.ndarray | None = None
        self.yaw = 0.0
        self.blend = 0.0
        self.arrival_side = 0.0
        # The visualizer moves the camera its viewport shows, the video renders VIEWER_CAMERA: set that one as well.
        try:
            from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view
        except ImportError as exc:
            log(f"WARNING: no direct control of the video camera ({exc}); it follows the visualizer's view")
            set_kit_renderer_camera_view = None
        self.set_renderer_view = set_kit_renderer_camera_view

    def update(self, pos: np.ndarray, yaw: float, person: np.ndarray, to_go: float) -> None:
        """Move on with the robot at ``pos``, ``to_go`` metres from the end of its route."""
        if self.pos is None:
            self.pos, self.yaw = np.array(pos, dtype=float), float(yaw)
        else:
            self.pos = 0.75 * self.pos + 0.25 * np.asarray(pos, dtype=float)
            dyaw = (yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw += 0.08 * dyaw
        f = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        left = np.array([-f[1], f[0], 0.0])
        eye = self.pos - self.back * f + self.side * left + np.array([0.0, 0.0, self.up])
        target = self.pos + self.ahead * f + np.array([0.0, 0.0, -0.15])

        b = float(np.clip((self.arrival_m - to_go) / (0.6 * self.arrival_m), 0.0, 1.0))
        self.blend = max(self.blend, b * b * (3 - 2 * b))  # smoothstep, and never back again
        mid = self.pos + self.arrival_aim * (person - self.pos) + np.array([0.0, 0.0, 0.35])
        d = person[:2] - self.pos[:2]
        d = d / max(float(np.linalg.norm(d)), 1e-6)
        across = np.array([-d[1], d[0], 0.0])
        if self.arrival_side == 0.0 and self.blend > 0.0:  # stay on the side the camera is on when the swing starts
            self.arrival_side = 1.0 if float(np.dot(eye - mid, across)) >= 0.0 else -1.0
        view = self.arrival_side * across - 0.35 * np.array([d[0], d[1], 0.0])
        view /= float(np.linalg.norm(view))
        arrival_eye = mid + self.arrival_dist * view + np.array([0.0, 0.0, self.arrival_up])
        self._look((1 - self.blend) * eye + self.blend * arrival_eye, (1 - self.blend) * target + self.blend * mid)

    def _look(self, eye: np.ndarray, target: np.ndarray) -> None:
        self.viz.set_camera_view(tuple(eye.tolist()), tuple(target.tolist()))
        if self.set_renderer_view is not None:
            self.set_renderer_view(eye=eye, target=target, camera_prim_path=VIEWER_CAMERA)


class Overlay:
    """Draws the numbers (top left) and a minimap with the robot's trail (top right) onto the frames."""

    def __init__(self, plan: RescuePlan, theme: str, height: int):
        from matplotlib import font_manager
        from PIL import ImageFont

        self.unit = height / 720  # all sizes below are for a picture 720 pixels high
        self.minimap, self.to_px = render_minimap(
            plan.tmap, plan.route, pins=plan.pins, goal_pin=plan.goal, size_px=self._px(230), theme=theme
        )
        self.title = "The robot walks to a person"
        self.caption = "the drone's map" if plan.site.mode == "drone_map" else "the site from above"
        regular = font_manager.findfont("DejaVu Sans")
        bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        self.font = ImageFont.truetype(regular, self._px(25))
        self.font_small = ImageFont.truetype(regular, self._px(20))
        self.font_bold = ImageFont.truetype(bold, self._px(27))
        self.trail: list[tuple[float, float]] = []
        self.minimap_xy: tuple[int, int] | None = None

    def _px(self, size: float) -> int:
        return round(size * self.unit)

    def draw(self, frame: np.ndarray, numbers: str, status: str, robot_xy: np.ndarray) -> np.ndarray:
        from PIL import Image

        img = Image.fromarray(frame).convert("RGBA")
        img, hud_right = self._draw_hud(img, numbers, status)
        minimap = self._draw_trail(robot_xy)
        size = minimap.size[0]
        if self.minimap_xy is None:  # beside the numbers, or below them in a narrow video
            x = img.size[0] - size - self._px(20)
            self.minimap_xy = (x, self._px(14 if x >= hud_right + self._px(16) else 170))
        self._paste_minimap(img, minimap, *self.minimap_xy)
        return np.asarray(img.convert("RGB"))

    def _draw_hud(self, img, numbers: str, status: str):
        """The picture with the title, the numbers and the status badge, and the right edge of their box."""
        from PIL import Image, ImageDraw

        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        px = self._px
        right = px(46) + max(d.textlength(self.title, font=self.font_bold), d.textlength(numbers, font=self.font))
        d.rounded_rectangle((px(14), px(14), right, px(98)), radius=px(10), fill=(*DARK, 165))
        d.text((px(30), px(21)), self.title, font=self.font_bold, fill=LIGHT)
        d.text((px(30), px(58)), numbers, font=self.font, fill=(225, 224, 217, 255))
        if status:
            arrived = status.startswith("Reached")
            text = ("✓ " if arrived else "✗ ") + status
            badge = (px(14), px(108), px(46) + d.textlength(text, font=self.font_bold), px(156))
            d.rounded_rectangle(badge, radius=px(10), fill=GREEN if arrived else RED)
            d.text((px(30), px(116)), text, font=self.font_bold, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img, layer), right

    def _draw_trail(self, robot_xy: np.ndarray):
        from PIL import Image, ImageDraw

        minimap = Image.fromarray(self.minimap.copy())
        d = ImageDraw.Draw(minimap)
        self.trail.append((float(robot_xy[0]), float(robot_xy[1])))
        cols, rows = self.to_px(*np.array(self.trail).T)
        if len(self.trail) > 1:
            d.line(list(zip(cols.tolist(), rows.tolist(), strict=True)), fill=BLUE, width=self._px(4))
        c, r, dot = float(cols[-1]), float(rows[-1]), self._px(8)
        d.ellipse((c - dot, r - dot, c + dot, r + dot), fill=BLUE, outline=CARD, width=self._px(2))
        return minimap

    def _paste_minimap(self, img, minimap, x: int, y: int) -> None:
        from PIL import Image, ImageDraw

        size = minimap.size[0]
        img.paste(Image.new("RGBA", (size + 6, size + 6), (*CARD, 255)), (x, y))
        img.paste(minimap.convert("RGBA"), (x + 3, y + 3))
        d = ImageDraw.Draw(img)
        d.text(
            (x + 3 + size - d.textlength(self.caption, font=self.font_small), y + size + self._px(12)),
            self.caption,
            font=self.font_small,
            fill=LIGHT,
            stroke_width=2,
            stroke_fill=(*DARK, 255),
        )


class WalkVideo:
    """Records ``rescue.mp4`` in ``run_dir``. A problem with the video is logged and does not stop the walk."""

    def __init__(self, args: Namespace, plan: RescuePlan, profile: RobotProfile, run_dir: Path, viz, env, term):
        self.args = args
        self.run_dir = run_dir
        self.viz = viz
        self.sim = env.sim
        self.term = term
        self.stride = max(1, args.video_stride)
        try:
            add_ground_to_horizon(env, term)
        except Exception as exc:
            log(f"WARNING: no ground beyond the site's edge ({exc})")
        self.writer = open_mp4_writer(run_dir / "rescue.mp4", args.video_fps)
        self.camera = FollowCam(viz, scale=profile.camera_scale) if args.camera == "follow" else None
        self.overlay = None
        try:
            self.overlay = Overlay(plan, args.theme, args.video_size[1])
        except Exception as exc:
            log(f"WARNING: no HUD overlay ({exc})")
        goal = plan.goal
        self.person = np.array([goal.x, goal.y, float(term.terrain_height(goal.xy[None])[0])])
        self._add_card(run_dir / "plan.png", seconds=3.0)
        speedup = playback_speedup(args.video_fps, env.step_dt, self.stride)
        log(f"video: every {self.stride} steps at {args.video_fps} fps = {speedup:g}x real time")

    def capture(self, step: int, t: float, states: RobotStates, walk: RobotWalk) -> None:
        """Add a frame that follows robot 0, whose walk is ``walk``."""
        if self.writer is None or step % self.stride != 0:
            return
        try:
            to_go = float(self.term.distance_to_goal[0])
            if self.camera is not None:
                self.camera.update(states.pos[0], float(states.yaw[0]), self.person, to_go)
            frame = capture_frame(self.sim, self.viz)
            if frame is None or not frame.any():
                return
            if self.overlay is not None:
                numbers = f"{t:.0f} s     {to_go:.0f} m to go"
                if walk.falls:
                    numbers += f"     falls: {len(walk.falls)}"
                frame = self.overlay.draw(frame, numbers, walk.status, states.pos[0, :2])
            self.writer.append_data(frame)
        except Exception as exc:
            log(f"WARNING: video capture failed ({exc}); continuing without video")
            self.writer.close()
            self.writer = None

    def finish(self) -> None:
        """Add the end card, close the file and write ``rescue_share.mp4``."""
        if self.writer is None:
            return
        video, share = self.run_dir / "rescue.mp4", self.run_dir / "rescue_share.mp4"
        try:
            if (self.run_dir / "walk.png").is_file():
                self._add_card(self.run_dir / "walk.png", seconds=4.0)
            self.writer.close()
            log(f"wrote {video} ({video.stat().st_size / 1e6:.1f} MB)")
            write_share_copy(video, share)
            log(f"wrote {share} ({share.stat().st_size / 1e6:.1f} MB, x264 crf {SHARE_CRF}: for sharing)")
        except Exception as exc:
            log(f"WARNING: closing the video or writing its smaller copy failed ({exc})")

    def _add_card(self, picture: Path, seconds: float) -> None:
        if self.args.no_cards:
            return
        frame = card_frame(picture, tuple(self.args.video_size))
        for _ in range(max(1, int(round(seconds * self.args.video_fps)))):
            self.writer.append_data(frame)


def open_walk_video(
    args: Namespace, plan: RescuePlan, profile: RobotProfile, run_dir: Path, env, term
) -> WalkVideo | None:
    viz = find_kit_visualizer(env.sim)
    if viz is None:
        log("WARNING: no Kit visualizer is active; no video")
        return None
    return WalkVideo(args, plan, profile, run_dir, viz, env, term)


def card_frame(picture: Path, size: tuple[int, int]) -> np.ndarray:
    """A figure fitted into a frame of ``size`` (width, height)."""
    from PIL import Image

    width, height = size
    im = Image.open(picture).convert("RGB")
    scale = min(width / im.width, height / im.height)
    im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), CARD)
    canvas.paste(im, ((width - im.width) // 2, (height - im.height) // 2))
    return np.asarray(canvas)


def write_share_copy(video: Path, share: Path) -> None:
    """A smaller H.264 copy with the same size and frame rate."""
    import subprocess

    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(video), "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", str(SHARE_CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(share),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, timeout=300)
