"""Fly the search mission in Isaac Sim and stream it live to the ground station (gcs/scripts/gcs.py).

    python scripts/sar_mission.py --checkpoint POLICY.pt                     # without a window
    python scripts/sar_mission.py --checkpoint POLICY.pt --viz kit --video   # live window and a recording

Either side may start first. Extra key=value arguments are Hydra overrides of the task config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True, help="TorchScript flight policy (exported/policy.pt).")
parser.add_argument(
    "--pilot",
    choices=("hover", "trajectory"),
    default="hover",
    help="What --checkpoint is: Isaac Lab's hover policy, or one trained on the trajectory-tracking task.",
)
parser.add_argument("--seed", type=int, default=0, help="Seed of the people and objects.")
parser.add_argument("--terrain_seed", type=int, default=None, help="Seed of the terrain (default: the standard one).")
parser.add_argument("--spacing", type=float, default=5.0, help="Distance between the survey lines [m].")
parser.add_argument("--altitude", type=float, default=4.0, help="Height above the highest terrain point [m].")
parser.add_argument("--speed", type=float, default=1.5, help="Speed of the carrot in transit and survey [m/s].")
parser.add_argument("--climb_speed", type=float, default=1.0, help="Speed of the carrot in the climb [m/s].")
parser.add_argument("--descent_speed", type=float, default=0.8, help="Speed of the carrot in the descent [m/s].")
parser.add_argument("--settle", type=float, default=1.5, help="Hover above the pad before the take-off [s].")
parser.add_argument("--max_time", type=float, default=None, help="End the mission after this much sim time [s].")
parser.add_argument("--gcs", type=str, default=None, help="Address of the ground station (default: $DRONE_GCS_ADDR).")
parser.add_argument("--gcs_root", type=str, default=None, help="Folder of the ground station (default: ../gcs).")
parser.add_argument("--no_gcs", action="store_true", help="Fly without the ground station.")
parser.add_argument("--wait_gcs", type=float, default=10.0, help="Wait this long for the ground station [s].")
parser.add_argument("--camera_every", type=int, default=1, help="Send every N-th camera frame (1 = 10 Hz).")
parser.add_argument("--jpeg", action="store_true", help="Send the camera images as JPEG instead of raw RGB.")
parser.add_argument(
    "--gt_boxes", action="store_true", help="Send the true object boxes with every frame (for gcs.py --detector gt)."
)
parser.add_argument(
    "--view",
    choices=("chase", "overview"),
    default="chase",
    help="Camera of the window and the video: follow the drone, or show the whole site.",
)
parser.add_argument("--no_scan_rays", action="store_true", help="Hide the mapping rays in the window and the video.")
parser.add_argument("--video", action="store_true", help="Record the window's camera to mission.mp4.")
parser.add_argument("--video_fps", type=int, default=10, help="Video frame rate; 10 is real time.")
parser.add_argument("--video_size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
parser.add_argument(
    "--window_pos", type=int, nargs=2, default=None, metavar=("X", "Y"), help="Position of the Isaac Sim window."
)
parser.add_argument("--kit_ui", action="store_true", help="Keep Isaac Sim's menus and panels.")
parser.add_argument(
    "--markers",
    action="store_true",
    help="Show the carrot and the path. The drone's camera sees them too when they are below it.",
)
parser.add_argument("--out", type=str, default=None, help="Run name under runs/ (or a path).")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import csv
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import torch

import drone_lab.tasks  # noqa: F401  (registers the tasks)
from drone_lab.gpu import gpu_memory_mib
from drone_lab.sar.camera import SAR_CAMERA
from drone_lab.sar.chase_view import (
    FollowCamera,
    ScanRays,
    ground_below,
    isolate_chase_view,
    rim_points,
    set_focal_length,
    spawn_ground_skirt,
)
from drone_lab.sar.mission import (
    PILOT_TASKS,
    ClearanceMonitor,
    MissionPlan,
    gt_objects,
    plan_mission,
    set_terrain_seed,
    survey_geometry,
)
from drone_lab.sar.scenario import Scenario, TerrainSite
from drone_lab.video import VideoRecorder, find_kit_visualizer

TASK = PILOT_TASKS[args_cli.pilot]
SITE = "/World/sar"
ZERO_THRUST = -1.0  # the action term maps it to 0 N
MAP_RESOLUTION = 0.25  # [m]
VIEWER_CAMERA = "/OmniverseKit_Persp"  # the window and the recorder render the same camera
RUN_NAME = f"seed{args_cli.seed}" + ("" if args_cli.terrain_seed is None else f"_terrain{args_cli.terrain_seed}")


def run_dir_for(out: str | None) -> Path:
    if out and ("/" in out or out.startswith("~")):
        return Path(out).expanduser().resolve()
    return PROJECT_ROOT / "runs" / (out or f"sar_mission_{RUN_NAME}")


@dataclass
class Mission:
    """Everything known before the simulator starts."""

    scenario: Scenario
    site: TerrainSite
    plan: MissionPlan
    geometry: dict[str, float]
    terrain_z: tuple[float, float]  # lowest and highest terrain point below the survey [m]


def prepare_mission(env_cfg) -> Mission:
    """Generate the site on the CPU, the same one the simulator will spawn, and plan the flight over it."""
    from drone_lab.sar.scene import scenario_for

    site_cfg = env_cfg.scene.sar_site.spawn
    site = TerrainSite(site_cfg.terrain_generator)
    scenario = scenario_for(site_cfg, site)
    pad = next(o for o in scenario.objects if o.category == "landing_pad")
    turn_band = 0.5 * args_cli.spacing + 0.5  # the U-turns run this far outside the area
    terrain_z = site.terrain_z_range(inset=-turn_band)
    flight_z = terrain_z[1] + args_cli.altitude
    plan = plan_mission(
        scenario.area,
        (float(pad.center[0]), float(pad.center[1]), float(pad.aabb_max[2])),
        flight_z,
        args_cli.spacing,
        speed=args_cli.speed,
        climb_speed=args_cli.climb_speed,
        descent_speed=args_cli.descent_speed,
    )
    # the hover policy tops out near 1.3 m/s, however fast the carrot is
    flown_speed = min(args_cli.speed, 1.25) if args_cli.pilot == "hover" else args_cli.speed
    geometry = survey_geometry(
        flight_z,
        args_cli.spacing,
        flown_speed,
        SAR_CAMERA.focal_px,
        (SAR_CAMERA.width, SAR_CAMERA.height),
        min_clearance=args_cli.altitude + SAR_CAMERA.mount_pos[2],
    )
    return Mission(scenario, site, plan, geometry, terrain_z)


def configure(env_cfg, plan: MissionPlan) -> None:
    """Fly the plan instead of the task's own survey, and set up the window or the recorder."""
    cmd = env_cfg.commands.survey_target
    cmd.pattern = "waypoints"
    cmd.waypoints = plan.waypoints.tolist()
    cmd.speed = plan.speeds[0]
    cmd.debug_vis = args_cli.markers
    # this script ends the mission: a touchdown is a contact too, and the landing comes after the survey
    env_cfg.terminations.collision = None
    env_cfg.terminations.survey_complete = None
    env_cfg.seed = args_cli.seed
    open_window = "kit" in (args_cli.visualizer or [])
    if open_window or args_cli.video:
        env_cfg.sim.visualizer_cfgs = [visualizer_cfg(env_cfg, plan, open_window)]
    if open_window:
        args_cli.kit_args = f"{args_cli.kit_args or ''} {window_kit_args()}".strip()
    else:
        args_cli.headless = True


def visualizer_cfg(env_cfg, plan: MissionPlan, open_window: bool):
    from isaaclab_visualizers.kit import KitVisualizerCfg

    from drone_lab.tasks.survey.config.arl_robot_1.survey_env_cfg import overview_camera

    if args_cli.view == "chase":  # the view of the first frame, then FollowCamera moves it
        lookat = tuple(plan.waypoints[0])
        eye = tuple(np.add(lookat, FollowCamera.offset))
    else:
        eye, lookat = overview_camera(env_cfg.scene.terrain.terrain_generator)
    return KitVisualizerCfg(
        headless=not open_window,
        window_width=args_cli.video_size[0],
        window_height=args_cli.video_size[1],
        eye=eye,
        lookat=lookat,
        background_color=None,  # show the sky, not a flat colour
    )


def window_kit_args() -> str:
    kit = []
    if args_cli.window_pos is not None:
        kit += [f"--/app/window/x={args_cli.window_pos[0]}", f"--/app/window/y={args_cli.window_pos[1]}"]
    if not args_cli.kit_ui:
        kit.append("--/app/window/hideUi=true")
    return " ".join(kit)


def open_link():
    """The connection to the ground station. It never blocks: a slow or absent station only costs frames."""
    root = args_cli.gcs_root or os.environ.get("DRONE_GCS_ROOT") or PROJECT_ROOT.parent / "gcs"
    root = Path(root).expanduser().resolve()
    if not (root / "drone_gcs" / "link.py").is_file():
        sys.exit(f"[sar_mission] no ground station in {root}: set --gcs_root or DRONE_GCS_ROOT, or fly with --no_gcs")
    sys.path.insert(0, str(root))
    from drone_gcs.link import Sender

    sender = Sender(args_cli.gcs, name=f"isaac-sar-seed{args_cli.seed}")
    print(f"[sar_mission] ground-station link: {sender.address_str}")
    return sender


def open_stream(sender, base, mission: Mission):
    """Announce the mission to the ground station and wait a little for it to connect."""
    from drone_gcs.isaac_bridge import IsaacLabStreamer

    stream = IsaacLabStreamer(sender, env_id=0, origin=base.scene.env_origins[0], jpeg=args_cli.jpeg)
    plan = mission.plan
    stream.mission(
        area=plan.area,
        resolution=MAP_RESOLUTION,
        planned_path=plan.waypoints,
        survey_altitude=plan.flight_z,
        mission_id=f"sar-{RUN_NAME}-{datetime.now():%Y%m%d-%H%M%S}",
        name=f"sar_{RUN_NAME}",
        ground_z=plan.home[2],
        z_range=mission.terrain_z,
        home=list(plan.home),
        pattern="lawnmower",
        spacing=args_cli.spacing,
        speed=args_cli.speed,
        phases=plan.to_dict()["phases"],
        seed=args_cli.seed,
        terrain_seed=args_cli.terrain_seed,
    )
    # the ground truth is only for the scorecard of the report
    stream.gt_objects(gt_objects(mission.scenario.objects))
    stream.gt_terrain(*terrain_truth(mission.site), MAP_RESOLUTION)
    if args_cli.wait_gcs > 0 and not sender.wait_connected(args_cli.wait_gcs):
        print(f"[sar_mission] no ground station after {args_cli.wait_gcs:g} s: flying anyway (it may join)")
    return stream


def terrain_truth(site: TerrainSite) -> tuple[np.ndarray, float, float]:
    """Terrain heights (ny, nx) on the map grid of the whole site, and the lower edges of its first cell in x and y."""
    x0, x1, y0, y1 = site.bounds
    xs = x0 + MAP_RESOLUTION * np.arange(round((x1 - x0) / MAP_RESOLUTION) + 1)
    ys = y0 + MAP_RESOLUTION * np.arange(round((y1 - y0) / MAP_RESOLUTION) + 1)
    xx, yy = np.meshgrid(xs, ys)
    heights = site.heights(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return heights.astype(np.float32), x0 - 0.5 * MAP_RESOLUTION, y0 - 0.5 * MAP_RESOLUTION


@dataclass
class Viewer:
    """The camera of the window and the video, and the scan dots that only it sees."""

    viz: Any  # Kit visualizer
    camera: FollowCamera | None  # None: fixed view
    rays: ScanRays | None

    def update(self, pos: np.ndarray, hits: np.ndarray | None, dt: float) -> None:
        """Set up the next render. ``hits`` is None before the first scan."""
        if self.camera is not None:
            from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

            eye, target = self.camera.update(pos, None if hits is None else ground_below(hits), dt)
            eye, target = tuple(eye.tolist()), tuple(target.tolist())
            self.viz.set_camera_view(eye, target)
            # without a window the visualizer does not move the renderer's camera
            set_kit_renderer_camera_view(eye=eye, target=target, camera_prim_path=VIEWER_CAMERA)
        if self.rays is not None and hits is not None:
            self.rays.update(hits)


def setup_viewer(base, mission: Mission) -> Viewer | None:
    """The viewer of the window or the recorder, None without either."""
    import isaaclab.sim as sim_utils

    viz = find_kit_visualizer(base.sim)
    if viz is None:
        return None
    stage = base.sim.stage
    x0, x1, y0, y1 = mission.site.bounds
    camera = None
    if args_cli.view == "chase":
        camera = FollowCamera(bounds=(x0 + 1.0, x1 - 1.0, y0 + 1.0, y1 - 1.0), swing_x=mission.plan.area[:2])
        set_focal_length(stage, VIEWER_CAMERA, camera.focal_length)
    drone_cameras = sim_utils.find_matching_prim_paths(base.scene.sensors["sar_camera"].cfg.prim_path)
    try:
        isolate_chase_view(stage, VIEWER_CAMERA, drone_cameras)
    except RuntimeError as exc:  # then the drone's camera, and with it the detector, would see the extras
        print(f"[sar_mission] WARNING: {exc}: the window shows the site only")
        return Viewer(viz, camera, None)
    rim_z = float(np.min(mission.site.heights(rim_points(mission.site.bounds))))
    spawn_ground_skirt(stage, mission.site.bounds, rim_z - 0.005, f"{SITE}/Looks/ground_grass")
    rays = None
    if not args_cli.no_scan_rays:
        rays = ScanRays(stage, base.scene.sensors["mapping_scanner"].num_rays)
    return Viewer(viz, camera, rays)


@dataclass
class Flight:
    """What the flight loop measured."""

    outcome: str = "timeout"
    t: float = 0.0
    s: float = 0.0  # where the carrot was before the last step [m]; a crash resets the carrot itself
    error: Exception | None = None  # to raise again once everything is saved
    wall_s: float = 0.0
    touchdown_t: float | None = None
    rows: list[list] = field(default_factory=list)  # of trajectory.csv
    step_ms: list[float] = field(default_factory=list)
    stream_ms: list[float] = field(default_factory=list)
    viewer_ms: list[float] = field(default_factory=list)
    video_ms: list[float] = field(default_factory=list)
    video_t: list[float] = field(default_factory=list)  # sim time of every video frame [s]
    camera_frames: int = 0
    vram_peak_mib: int = 0


def fly(base, policy, plan: MissionPlan, stream, clearance: ClearanceMonitor, viewer: Viewer | None, video) -> Flight:
    """Fly the plan until the drone has landed, crashed or run out of time. ``stream`` and ``video`` may be None.

    Ctrl+C and errors end up in the result, so that the mission can be saved first.
    """
    max_time = args_cli.max_time or (1.5 * plan.length / min(args_cli.speed, 1.0) + 60.0)
    flight = Flight(vram_peak_mib=gpu_memory_mib())
    obs, _ = base.reset()
    t_wall = time.time()
    print(f"[sar_mission] flying: {plan.length:.0f} m planned, time limit {max_time:.0f} s", flush=True)
    try:
        with torch.inference_mode():
            flight_loop(base, policy, obs, plan, max_time, flight, stream, clearance, viewer, video)
    except KeyboardInterrupt:
        flight.outcome = "aborted"
        print(f"\n[sar_mission] Ctrl+C at t={flight.t:.1f} s: ending the mission")
    except Exception as exc:
        flight.outcome, flight.error = "aborted", exc
        print(
            f"[sar_mission] ERROR at t={flight.t:.1f} s ({type(exc).__name__}: {exc}): ending the mission, "
            "the traceback follows"
        )
    flight.wall_s = time.time() - t_wall
    flight.vram_peak_mib = max(flight.vram_peak_mib, gpu_memory_mib())
    return flight


def flight_loop(
    base, policy, obs, plan: MissionPlan, max_time, flight: Flight, stream, clearance, viewer, video
) -> None:
    """The steps of :func:`fly` until the mission is over. ``flight`` gets what happens in them and how it ended."""
    step_dt = base.step_dt
    term = base.command_manager.get_term("survey_target")
    robot = base.scene["robot"]
    scanner = base.scene.sensors["mapping_scanner"]
    camera = base.scene.sensors["sar_camera"]
    contacts = base.scene.sensors["contact_forces"]
    settle_steps = max(0, round(args_cli.settle / step_dt))
    motors_off = torch.full((base.num_envs, base.action_manager.total_action_dim), ZERO_THRUST, device=base.device)
    pos = robot.data.root_pos_w.torch[0].cpu().numpy()
    hits = None
    started = time.time()
    for step in range(math.ceil(max_time / step_dt)):
        s = flight.s = float(term.s[0])
        phase = plan.phase(s)
        term.cfg.speed = 0.0 if step < settle_steps else plan.speed(s)
        actions = motors_off if flight.touchdown_t is not None else policy(obs["policy"])
        if viewer is not None:
            t0 = time.perf_counter()
            viewer.update(pos, hits, step_dt)
            flight.viewer_ms.append(ms_since(t0))

        t0 = time.perf_counter()
        obs, _, terminated, _, _ = base.step(actions)
        _ = camera.data  # without a window the camera renders when it is read: part of the step's time
        torch.cuda.synchronize()
        flight.step_ms.append(ms_since(t0))
        t = flight.t = (step + 1) * step_dt

        if bool(terminated[0]):  # the env has been reset already, so there is nothing left to stream
            flight.outcome = "crashed"
            print(f"[sar_mission] the drone crashed (flip / fall) at t={t:.1f} s in phase {phase}")
            return
        force = contact_force(contacts)
        if force > 1.0 and flight.touchdown_t is None:
            if phase not in ("descent", "touchdown"):
                flight.outcome = "crashed"
                print(f"[sar_mission] collision ({force:.1f} N) at t={t:.1f} s in phase {phase}")
                return
            flight.touchdown_t = t
            print(f"[sar_mission] touchdown at t={t:.1f} s: motors off", flush=True)
        if flight.touchdown_t is not None:
            phase = "landed"

        pos = robot.data.root_pos_w.torch[0].cpu().numpy()
        hits = scanner.data.ray_hits_w.torch[0].cpu().numpy()
        clearance.update(t, pos, phase, hits)
        if stream is not None:
            stream_step(stream, base, plan, flight, step, phase)
        flight.rows.append(trajectory_row(t, phase, pos, robot, term))
        if video is not None and step >= settle_steps:
            record_frame(video, flight)

        if step % 100 == 0:
            flight.vram_peak_mib = max(flight.vram_peak_mib, gpu_memory_mib())
        if step % 200 == 0:
            rate = (step + 1) / max(time.time() - started, 1e-6)
            print(
                f"[sar_mission] t={t:6.1f} s  {phase:9s} {100 * s / plan.length:5.1f} %  "
                f"z {pos[2]:5.2f} m  sim {rate:4.1f} steps/s",
                flush=True,
            )
        if flight.touchdown_t is not None and t - flight.touchdown_t >= 1.0:
            flight.outcome = "landed"
            return
        if bool(term.done[0]) and float(term.time_since_done[0]) > 5.0:
            flight.outcome = "complete"  # hovers over the pad without touching it
            return


def stream_step(stream, base, plan: MissionPlan, flight: Flight, step: int, phase: str) -> None:
    """Send the ground station the state of the drone, its scan and its camera image."""
    t0 = time.perf_counter()
    sensors = base.scene.sensors
    carrot = base.command_manager.get_term("survey_target").carrot_w[0]
    stream.telemetry(flight.t, base.scene["robot"], wp_index=plan.waypoint_index(flight.s), carrot=carrot, phase=phase)
    stream.scan(flight.t, sensors["mapping_scanner"])
    if step % max(1, args_cli.camera_every) == 0:
        flight.camera_frames += send_camera_frame(stream, flight.t, sensors["sar_camera"])
    flight.stream_ms.append(ms_since(t0))


def ms_since(t0: float) -> float:
    return 1000.0 * (time.perf_counter() - t0)


def contact_force(contact_sensor) -> float:
    """Largest recent contact force on any part of the drone [N]."""
    forces = contact_sensor.data.net_normal_forces_w_history.torch[0]
    return float(torch.linalg.norm(forces, dim=-1).max())


def send_camera_frame(stream, t: float, camera) -> int:
    """Returns the number of frames sent, 0 or 1."""
    extra = {"gt_boxes": frame_boxes(camera)} if args_cli.gt_boxes else {}
    return int(stream.camera(t, camera, **extra))


def record_frame(video: VideoRecorder, flight: Flight) -> None:
    t0 = time.perf_counter()
    if video.add_frame():
        flight.video_t.append(round(flight.t, 3))
        flight.video_ms.append(ms_since(t0))


def frame_boxes(camera) -> list[dict]:
    """The labelled objects in the current frame, with boxes in continuous pixel coordinates."""
    from drone_lab.sar.labels import instance_boxes
    from drone_lab.sar.scene import read_camera

    fr = read_camera(camera, 0, ("instance_segmentation",))
    out = []
    for b in instance_boxes(fr["instance_segmentation"], fr["info"], SITE):
        x0, y0, x1, y1 = b.bbox_xyxy
        out.append({"class": b.label, "name": b.name, "box": [x0, y0, x1 + 1, y1 + 1], "pixels": b.pixels})
    return out


def trajectory_row(t: float, phase: str, pos: np.ndarray, robot, term) -> list:
    quat = robot.data.root_quat_w.torch[0].cpu().numpy()
    vel = robot.data.root_lin_vel_w.torch[0].cpu().numpy()
    carrot = term.carrot_w[0].cpu().numpy()
    return [round(t, 3), phase, *pos.round(4), *quat.round(5), *vel.round(4), *carrot.round(4)]


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }


def save_outputs(run_dir: Path, mission: Mission, flight: Flight, stats: dict, link: dict | None) -> dict:
    """Write mission.json, trajectory.csv and the times of the video frames; returns what is in mission.json."""
    wall = max(flight.wall_s, 1e-6)
    summary = {
        "task": TASK,
        "pilot": args_cli.pilot,
        "seed": args_cli.seed,
        "terrain_seed": args_cli.terrain_seed,
        "checkpoint": str(Path(args_cli.checkpoint).expanduser().resolve()),
        "outcome": flight.outcome,
        "sim_time_s": round(flight.t, 2),
        "wall_time_s": round(flight.wall_s, 1),
        "real_time_factor": round(flight.t / wall, 2),
        "plan": mission.plan.to_dict(),
        "survey_geometry": {k: round(v, 3) for k, v in mission.geometry.items()},
        "stats": stats,
        "timing_ms": {
            "env_step": percentiles(flight.step_ms),
            "streaming": percentiles(flight.stream_ms),
            "viewer": percentiles(flight.viewer_ms),
            "video": percentiles(flight.video_ms),
        },
        "loop_hz": round(len(flight.step_ms) / wall, 2),
        "camera_frames_sent": flight.camera_frames,
        "link": link,
        "link_mb_per_s": round(link.get("sent_bytes", 0) / 1e6 / wall, 2) if link else None,
        "vram_peak_mib": flight.vram_peak_mib,
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    (run_dir / "mission.json").write_text(json.dumps(summary, indent=1))
    columns = ["t", "phase", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "cx", "cy", "cz"]
    write_csv(run_dir / "trajectory.csv", columns, flight.rows)
    if flight.video_t:  # gcs/scripts/compose_video.py lines the video up with the ground station's recording
        write_csv(run_dir / "mission_frames.csv", ["frame", "t"], enumerate(flight.video_t))
    return summary


def write_csv(path: Path, columns: list[str], rows) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        w.writerows(rows)


def print_plan(mission: Mission) -> None:
    plan, g = mission.plan, mission.geometry
    print(
        f"[sar_mission] site seed {args_cli.seed}: {len(mission.scenario.objects)} objects, pad at "
        f"({plan.home[0]:.1f}, {plan.home[1]:.1f}); flight z {plan.flight_z:.2f} m, {args_cli.spacing:g} m lines, "
        f"path {plan.length:.0f} m"
    )
    print(
        f"[sar_mission] camera footprint {g['footprint_across_m']:.1f} x {g['footprint_along_m']:.1f} m "
        f"({g['gsd_cm_per_px']:.2f} cm/px), side overlap {g['side_overlap_pct']:.0f} %, "
        f"narrowest swath {g['min_swath_m']:.1f} m, forward overlap {g['forward_overlap_pct']:.0f} %"
    )


def print_result(flight: Flight, summary: dict) -> None:
    steps, link = summary["timing_ms"], summary["link"]
    print(
        f"[sar_mission] {flight.outcome} after {flight.t:.1f} s sim time ({flight.wall_s:.0f} s wall, "
        f"{summary['real_time_factor']:.2f}x real time, {summary['loop_hz']:.1f} steps/s); env.step "
        f"{steps['env_step']['mean']} ms mean, streaming {steps['streaming']['mean']} ms; "
        f"{flight.camera_frames} camera frames sent; closest approach "
        f"{summary['stats']['closest_approach']['closest_m']} m; VRAM peak {flight.vram_peak_mib} MiB",
        flush=True,
    )
    if link:
        print(
            f"[sar_mission] link: {link.get('sent', 0)} messages, {link.get('sent_bytes', 0) / 1e6:.0f} MB "
            f"({summary['link_mb_per_s']} MB/s), dropped {link.get('dropped', 0)} {link.get('dropped_by_type')}"
        )


def main() -> None:
    import gymnasium as gym

    from isaaclab_tasks.utils import parse_env_cfg

    from drone_lab.sar.scene import get_spawned_scenario

    overrides = [*hydra_overrides, "physics=isaacsim_physx", f"env.scene.sar_site.spawn.seed={args_cli.seed}"]
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1, overrides=overrides)
    if args_cli.terrain_seed is not None:
        set_terrain_seed(env_cfg, args_cli.terrain_seed)
    mission = prepare_mission(env_cfg)
    print_plan(mission)
    configure(env_cfg, mission.plan)
    run_dir = run_dir_for(args_cli.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    sender = None if args_cli.no_gcs else open_link()

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(TASK, cfg=env_cfg)
        base = env.unwrapped
        policy = torch.jit.load(str(Path(args_cli.checkpoint).expanduser()), map_location=base.device)
        policy.eval()
        spawned = get_spawned_scenario(SITE)
        if spawned is not None and spawned.ground_truth(SITE) != mission.scenario.ground_truth(SITE):
            print("[sar_mission] WARNING: the spawned site differs from the CPU one; using the spawned one")
            mission.scenario = spawned
        mission.scenario.save_ground_truth(run_dir / "ground_truth.json", SITE)

        stream = None if sender is None else open_stream(sender, base, mission)
        viewer = setup_viewer(base, mission)
        video = None
        if args_cli.video:
            video = VideoRecorder(base.sim, run_dir / "mission.mp4", args_cli.video_fps, base.step_dt)

        clearance = ClearanceMonitor(mission.scenario.objects)
        flight = fly(base, policy, mission.plan, stream, clearance, viewer, video)
        stats = {
            "closest_approach": clearance.summary(),
            "flight_time_s": round(flight.t, 2),
            "touchdown_t": flight.touchdown_t,
            "progress_pct": round(100.0 * flight.s / mission.plan.length, 1),
        }
        link = None
        if stream is not None:
            stream.end(flight.outcome, t=flight.t, flush_timeout=5.0, stats=stats)
            link = sender.stats()
            sender.close()
        print_result(flight, save_outputs(run_dir, mission, flight, stats, link))
        if video is not None:
            video.close()
        print(f"[sar_mission] wrote {run_dir}", flush=True)
        try:
            env.close()
        except Exception as exc:  # the results are written, so a failing shutdown is only worth a warning
            print(f"[sar_mission] WARNING: env.close() failed ({exc})")
        if flight.error is not None:
            raise flight.error  # for the exit status: 1 after an error


if __name__ == "__main__":
    main()
