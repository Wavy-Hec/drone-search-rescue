"""Render a site in Isaac Sim and check that its sizes, positions and labels match the generated scenario.

    python scripts/sar_preview.py                 # seed 0: overview, photo map, drone frames, checks (GPU)
    python scripts/sar_preview.py --no_sim        # only the ground truth and the object map (CPU)

Writes to runs/sar_preview_seed<N>/. Extra key=value arguments are Hydra overrides of the task config.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drone_lab.sar.people import PEOPLE_STYLES

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--seed", type=int, default=0, help="Seed of the people and objects.")
parser.add_argument(
    "--people_style",
    choices=PEOPLE_STYLES,
    default=None,
    help="'natural' (the default: posed victims and responders) or 'tpose' (the characters as they come).",
)
parser.add_argument("--closeups", action="store_true", help="Also render a close-up of one person per pose.")
parser.add_argument("--closeup_size", type=int, nargs=2, default=(1280, 800), metavar=("W", "H"))
parser.add_argument(
    "--closeup_people", nargs="*", default=None, help="Close-ups of these people instead, e.g. person_08."
)
parser.add_argument("--out", type=str, default=None, help="Run name under runs/ (or a path).")
parser.add_argument("--no_sim", action="store_true", help="Only the ground truth and the object map, on the CPU.")
parser.add_argument(
    "--bench_only", action="store_true", help="Only measure the render time and memory of the drone's camera."
)
parser.add_argument(
    "--no_camera", action="store_true", help="With --bench_only: without the drone's camera, for comparison."
)
parser.add_argument(
    "--aa",
    choices=("task", "Off", "FXAA", "DLSS", "TAA", "DLAA"),
    default="task",
    help="RTX anti-aliasing of all cameras ('task': as the task sets it).",
)
parser.add_argument("--warmup", type=int, default=8, help="Env steps at a pose before the frame is read.")
parser.add_argument("--bench_steps", type=int, default=60, help="Env steps of the benchmark.")
parser.add_argument("--overview_size", type=int, nargs=2, default=(1600, 900), metavar=("W", "H"))
parser.add_argument("--photo_size", type=int, default=1600, help="Side of the square photo map [px].")
args_cli, hydra_overrides = parser.parse_known_args()
if args_cli.no_camera and not args_cli.bench_only:
    parser.error("--no_camera needs --bench_only")
if not args_cli.no_sim:
    from isaaclab.app import add_launcher_args, launch_simulation

    add_launcher_args(parser)
    args_cli, hydra_overrides = parser.parse_known_args()

import numpy as np

from drone_lab.gpu import gpu_memory_mib
from drone_lab.sar.camera import world_to_pixel
from drone_lab.sar.labels import CLASS_COLORS, class_map, colorize_classes, instance_boxes
from drone_lab.sar.scenario import Scenario, ScenarioCfg, TerrainSite
from drone_lab.sar.site_checks import check_labels, check_person_boxes, check_stage
from drone_lab.sar.topdown import plot_object_map
from drone_lab.sar.viewpoints import closeups, drone_targets, survey_path

TASK = "DroneLab-SAR-ARL-Robot-1-v0"
SITE = "/World/sar"
SEG = "instance_segmentation"
CAMERAS = ("sar_camera", "overview_camera", "topdown_camera", "closeup_camera")
PHOTO_HEIGHT = 75.0  # of the camera of the photo map [m]


def run_dir_for(out: str | None, seed: int, people_style: str | None) -> Path:
    if out and ("/" in out or out.startswith("~")):
        return Path(out).expanduser().resolve()
    suffix = f"_{people_style}" if people_style not in (None, ScenarioCfg.people_style) else ""
    return PROJECT_ROOT / "runs" / (out or f"sar_preview_seed{seed}{suffix}")


class VramMonitor:
    """Polls the GPU memory of this process every second [MiB]."""

    def __init__(self):
        self.samples: list[tuple[float, int]] = []  # (seconds since the start, MiB)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            self.samples.append((round(time.time() - t0, 1), gpu_memory_mib()))
            self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


class HeldDrone:
    """Steps the simulator with the drone held in place."""

    def __init__(self, base):
        import torch

        self.base = base
        self.device = base.device
        self.no_action = torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
        self.env_ids = torch.tensor([0], device=base.device)

    def step_at(self, x: float, y: float, z: float, steps: int, yaw: float = 0.0) -> None:
        import torch

        half = 0.5 * yaw
        pose = [[x, y, z, 0.0, 0.0, math.sin(half), math.cos(half)]]
        pose = torch.tensor(pose, device=self.device, dtype=torch.float32)
        at_rest = torch.zeros(1, 6, device=self.device)
        robot = self.base.scene["robot"]
        for _ in range(steps):
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=self.env_ids)
            robot.write_root_velocity_to_sim_index(root_velocity=at_rest, env_ids=self.env_ids)
            self.base.step(self.no_action)


def add_cameras(env_cfg, site: TerrainSite) -> None:
    """Add the cameras of the overview, the photo map and the close-ups to the scene."""
    from drone_lab.sar.scene import fixed_camera_cfg

    x0, x1, y0, y1 = site.bounds
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    span = max(x1 - x0, y1 - y0)
    env_cfg.scene.overview_camera = fixed_camera_cfg(
        "/World/sar_preview/overview_cam",
        eye=(cx - 26.0, cy - 58.0, 42.0),
        target=(cx, cy - 6.0, -6.0),
        width=args_cli.overview_size[0],
        height=args_cli.overview_size[1],
        hfov_deg=60.0,
    )
    env_cfg.scene.topdown_camera = fixed_camera_cfg(
        "/World/sar_preview/topdown_cam",
        eye=(cx, cy, PHOTO_HEIGHT),
        target=(cx, cy, 0.0),
        width=args_cli.photo_size,
        height=args_cli.photo_size,
        hfov_deg=2.0 * math.degrees(math.atan(0.5 * span / PHOTO_HEIGHT)),
    )
    if args_cli.closeups:  # render_closeups moves it to each person
        env_cfg.scene.closeup_camera = fixed_camera_cfg(
            "/World/sar_preview/closeup_cam",
            eye=(cx, cy - 5.0, 3.0),
            target=(cx, cy, 0.0),
            width=args_cli.closeup_size[0],
            height=args_cli.closeup_size[1],
            hfov_deg=50.0,
        )


def share_rtx_settings(env_cfg) -> None:
    """Give all cameras the settings of the drone's camera: they are process-wide, and Isaac Lab wants them equal."""
    cameras = [c for c in (getattr(env_cfg.scene, name, None) for name in CAMERAS) if c is not None]
    for camera in cameras:
        if camera is not env_cfg.scene.sar_camera:
            camera.renderer_cfg.global_settings = env_cfg.scene.sar_camera.renderer_cfg.global_settings.copy()
        if args_cli.aa != "task":
            camera.renderer_cfg.global_settings.antialiasing_mode = args_cli.aa


def benchmark(drone: HeldDrone, scenario: Scenario, flight_z: float) -> dict:
    import torch

    sensors = drone.base.scene.sensors
    camera = sensors.get("sar_camera")
    x, y = scenario.home[0] + 3.0, scenario.home[1]
    drone.step_at(x, y, flight_z, 5)
    torch.cuda.synchronize()
    t_start = time.time()
    times = []
    for _ in range(args_cli.bench_steps):
        t0 = time.time()
        drone.step_at(x, y, flight_z, 1)
        if camera is not None:
            _ = camera.data.output["rgb"]  # the frame is rendered when it is read
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    ms = np.asarray(times[3:]) * 1000.0
    return {
        "steps": args_cli.bench_steps,
        "render_products": sum(1 for name in CAMERAS if name in sensors),
        "env_step_ms_mean": round(float(ms.mean()), 1),
        "env_step_ms_p50": round(float(np.percentile(ms, 50)), 1),
        "env_step_ms_p95": round(float(np.percentile(ms, 95)), 1),
        "env_step_ms_max": round(float(ms.max()), 1),
        "loop_hz": round(1000.0 / float(ms.mean()), 1),
        "wall_s": round(time.time() - t_start, 1),
        "note": "one env.step = 10 physics steps + one RTX render of every camera + data fetch",
    }


def render_site(run_dir: Path, sensors: dict, scenario: Scenario) -> dict:
    """The overview and the photo map; returns the label checks of both."""
    from drone_lab.sar.scene import read_camera

    overview = read_camera(sensors["overview_camera"], 0, ("rgb", SEG))
    photo = read_camera(sensors["topdown_camera"], 0, ("rgb", SEG))
    save_png(run_dir / "overview.png", overview["rgb"])
    save_png(run_dir / "overview_classes.png", colorize_classes(class_map(overview[SEG], overview["info"])))
    save_png(run_dir / "photo_map.png", photo["rgb"])
    photo_boxes = instance_boxes(photo[SEG], photo["info"], SITE)
    objects = scenario.labeled()
    uv, _ = world_to_pixel([o.center for o in objects], photo["pos_w"], photo["quat_w_ros"], photo["K"])
    pins = [(u, v, CLASS_COLORS[o.category]) for (u, v), o in zip(uv.tolist(), objects, strict=True)]
    save_png(run_dir / "photo_map_pins.png", draw_boxes(photo["rgb"], photo_boxes, pins))
    return {
        "photo_map_labels": check_labels(photo_boxes, scenario),
        "overview_labels": check_labels(instance_boxes(overview[SEG], overview["info"], SITE), scenario),
    }


def render_closeups(out_dir: Path, drone: HeldDrone, scenario: Scenario, site: TerrainSite, people_points) -> list:
    """A close-up of one person per pose, with the drone waiting over its pad."""
    import torch

    from drone_lab.sar.scene import read_camera

    clear_folder(out_dir)
    camera = drone.base.scene.sensors["closeup_camera"]
    x, y, z = scenario.home
    rows = []
    for k, (tag, person, eye, target) in enumerate(closeups(scenario, site, args_cli.closeup_people)):
        camera.set_world_poses_from_view(
            torch.tensor([eye], dtype=torch.float32, device=drone.device),
            torch.tensor([target], dtype=torch.float32, device=drone.device),
        )
        drone.step_at(x, y, z + 0.8, args_cli.warmup)
        frame = read_camera(camera, 0, ("rgb", SEG))
        name = f"{k:02d}_{tag}_{person.name}"
        boxes = instance_boxes(frame[SEG], frame["info"], SITE)
        save_png(out_dir / f"{name}_rgb.png", frame["rgb"])
        save_png(out_dir / f"{name}_boxes.png", draw_boxes(frame["rgb"], boxes))
        save_png(out_dir / f"{name}_classes.png", colorize_classes(class_map(frame[SEG], frame["info"])))
        box = next((b for b in boxes if b.name == person.name), None)
        people_boxes = check_person_boxes(boxes, frame, people_points)
        rows.append(
            {
                "frame": name,
                "target": person.name,
                "pose": person.pose,
                "group": person.group,
                "camera_pos_w": [round(float(v), 3) for v in frame["pos_w"]],
                "target_box": box.to_dict() if box else None,
                "target_iou_seg_vs_mesh": next(
                    (p["iou_seg_vs_mesh"] for p in people_boxes if p["name"] == person.name), None
                ),
                "people_boxes": people_boxes,
                "label_check": check_labels(boxes, scenario),
            }
        )
    return rows


def render_drone_frames(out_dir: Path, drone: HeldDrone, scenario: Scenario, flight_z: float, people_points) -> tuple:
    """What the drone's camera sees above chosen objects; returns the checks of the frames and the timing."""
    from drone_lab.sar.scene import read_camera

    clear_folder(out_dir)
    camera = drone.base.scene.sensors["sar_camera"]
    rows, seconds = [], []
    for k, (tag, target, x, y, yaw) in enumerate(drone_targets(scenario)):
        t0 = time.time()
        drone.step_at(x, y, flight_z, args_cli.warmup, yaw)
        frame = read_camera(camera, 0, ("rgb", "distance_to_image_plane", SEG))
        seconds.append(time.time() - t0)
        rows.append(save_drone_frame(out_dir, f"{k:02d}_{tag}", target, frame, scenario, people_points))
    timing = {
        "count": len(rows),
        "warmup_steps_per_frame": args_cli.warmup,
        "seconds_per_saved_frame": round(float(np.mean(seconds)), 2),
    }
    return rows, timing


def save_drone_frame(out_dir: Path, name: str, target, frame: dict, scenario: Scenario, people_points) -> dict:
    rgb, depth, seg, info = frame["rgb"], frame["distance_to_image_plane"], frame[SEG], frame["info"]
    boxes = instance_boxes(seg, info, SITE)
    h, w = seg.shape
    centers = [o.center for o in scenario.labeled()]
    uv, center_depth = world_to_pixel(centers, frame["pos_w"], frame["quat_w_ros"], frame["K"])
    visible = (center_depth > 0) & (uv >= 0).all(axis=1) & (uv < (w, h)).all(axis=1)
    pins = [(u, v, (255, 255, 255)) for u, v in uv[visible].tolist()]
    save_png(out_dir / f"{name}_rgb.png", rgb)
    save_png(out_dir / f"{name}_depth.png", depth_png(depth))
    save_png(out_dir / f"{name}_classes.png", colorize_classes(class_map(seg, info)))
    save_png(out_dir / f"{name}_boxes.png", draw_boxes(rgb, boxes, pins))
    camera_pose = {key: frame[key] for key in ("K", "pos_w", "quat_w_ros")}
    np.savez_compressed(out_dir / f"{name}.npz", rgb=rgb, depth=depth, instance_id=seg, **camera_pose)

    box = next((b for b in boxes if b.name == target.name), None)
    min_side = None
    if box is not None:
        x0, y0, x1, y1 = box.bbox_xyxy
        min_side = min(x1 - x0 + 1, y1 - y0 + 1)
    checks = {
        "frame": name,
        "target": target.name,
        "target_class": target.category,
        "target_pose": target.pose,
        "people_boxes": check_person_boxes(boxes, frame, people_points),
        "camera_pos_w": [round(float(v), 3) for v in frame["pos_w"]],
        "camera_height_above_target_ground_m": round(float(frame["pos_w"][2] - target.ground_z), 3),
        "depth_at_center_m": round(float(depth[h // 2, w // 2]), 3),
        "target_height_from_depth_m": None if box is None else height_from_depth(depth, seg, box),
        "target_expected_height_m": round(float(target.aabb_max[2] - target.aabb_min[2]), 3),
        "target_box": box.to_dict() if box else None,
        "target_box_min_side_px": min_side,
        "label_check": check_labels(boxes, scenario),
    }
    details = {
        "boxes": [b.to_dict() for b in boxes],
        "id_to_labels": {str(k): v for k, v in (info.get("idToLabels") or {}).items()},
        "id_to_semantics": {str(k): v for k, v in (info.get("idToSemantics") or {}).items()},
    }
    (out_dir / f"{name}_labels.json").write_text(json.dumps(checks | details, indent=1))
    return checks


def height_from_depth(depth: np.ndarray, seg: np.ndarray, box) -> float | None:
    """How far an object rises above the ground around it [m], None if too little of the ground is in the picture."""
    mask = np.isin(seg, list(box.ids))
    x0, y0, x1, y1 = box.bbox_xyxy
    margin = 25
    ground = np.zeros_like(mask)
    ground[max(0, y0 - margin) : y1 + margin + 1, max(0, x0 - margin) : x1 + margin + 1] = True
    ground &= ~mask & (seg <= 1)  # ids 0 and 1 are not labelled
    if ground.sum() <= 50:
        return None
    return round(float(np.median(depth[ground]) - np.percentile(depth[mask], 2)), 3)


def clear_folder(folder: Path) -> None:
    """Delete the files of an earlier run of the same name."""
    for path in folder.glob("*"):
        if path.is_file():
            path.unlink()


def save_png(path: Path, img: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(img)).save(path)


def depth_png(depth: np.ndarray) -> np.ndarray:
    import matplotlib

    ok = np.isfinite(depth) & (depth > 0)
    lo, hi = (np.percentile(depth[ok], 1), np.percentile(depth[ok], 99)) if ok.any() else (0.0, 1.0)
    t = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (matplotlib.colormaps["turbo"](t)[..., :3] * 255).astype(np.uint8)
    rgb[~ok] = 0
    return rgb


def draw_boxes(rgb: np.ndarray, boxes, pins=()) -> np.ndarray:
    """The image with the boxes and with a cross at every pin ``(u, v, color)``."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(rgb))
    draw = ImageDraw.Draw(img)
    for b in boxes:
        color = CLASS_COLORS.get(b.label, (255, 255, 255))
        x0, y0, x1, y1 = b.bbox_xyxy
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        tag = f"{b.label} {b.name.split('_')[-1]} {x1 - x0 + 1}x{y1 - y0 + 1}"
        draw.text((x0 + 2, max(0, y0 - 11)), tag, fill=color)
    for u, v, color in pins:
        draw.line([u - 5, v, u + 5, v], fill=color, width=2)
        draw.line([u, v - 5, u, v + 5], fill=color, width=2)
    return np.asarray(img)


def save_scenario(run_dir: Path, scenario: Scenario, site: TerrainSite) -> None:
    gt_path = scenario.save_ground_truth(run_dir / "ground_truth.json", SITE)
    map_path = plot_object_map(scenario, site, run_dir / "object_map.png", path_xy=survey_path(scenario)[:, :2])
    print(f"[sar_preview] wrote {gt_path}\n[sar_preview] wrote {map_path}")


def make_summary(scenario: Scenario, checks: dict, timing: dict, run_dir: Path) -> str:
    people = checks["people_on_terrain"]
    bench = timing["bench"]
    lines = [
        f"SAR preview, seed {scenario.cfg.seed}, {scenario.cfg.people_style} people: {run_dir}",
        "objects: " + ", ".join(f"{k} {v}" for k, v in scenario.counts().items() if v),
        f"scenario spawned == CPU scenario: {checks['scenario_matches_cpu']}; flight z {checks['flight_z']}",
    ]
    if "terrain" in checks:
        t = checks["terrain"]
        lines.append(
            f"terrain: stage {t['stage_vertices']} vertices vs CPU {t['cpu_vertices']}, max diff {t['max_abs_diff_m']}"
        )
    lines += [
        f"stage boxes vs scenario: max error {checks['max_box_error_m_excluding_trees']} m (trees excluded); "
        f"label mismatches {checks['label_mismatches']}; prims with leftover asset labels "
        f"{checks['objects_with_descendant_labels']}",
        f"people on the terrain: {people['people']} people, lowest mesh point {people['min_clearance_m']} m above the "
        f"terrain under it, sinking >1 cm {people['people_sinking_over_1cm']}, without ground contact "
        f"{people['people_without_contact']}, max |bottom - ground| {people['max_bottom_minus_ground_m']} m",
    ]
    for key in ("photo_map_labels", "overview_labels"):
        if key in checks:
            c = checks[key]
            lines.append(
                f"{key}: {c['objects_seen']} objects seen, {c['correct']} correct, wrong {c['wrong']}, "
                f"not in site {c['not_in_site'][:4]}"
            )
    for fr in checks.get("drone_frames", []):
        lc = fr["label_check"]
        ious = [p["iou_seg_vs_mesh"] for p in fr["people_boxes"]]
        lines.append(
            f"frame {fr['frame']}: target {fr['target']} ({fr['target_pose']}) box min side "
            f"{fr['target_box_min_side_px']} px, height from depth {fr['target_height_from_depth_m']} m "
            f"(expected {fr['target_expected_height_m']}), "
            f"camera {fr['camera_height_above_target_ground_m']} m "
            f"above its ground; labels {lc['correct']}/{lc['objects_seen']} correct, wrong {lc['wrong']}"
            + (f"; person boxes vs meshes IoU {ious}" if ious else "")
        )
    for cu in checks.get("closeups", []):
        lc, box = cu["label_check"], cu["target_box"]
        lines.append(
            f"close-up {cu['frame']}: {cu['pose']}{' (responder)' if cu['group'] else ''}, box "
            f"{box['bbox_xyxy'] if box else None}, IoU seg vs mesh {cu['target_iou_seg_vs_mesh']}; labels "
            f"{lc['correct']}/{lc['objects_seen']} correct, wrong {lc['wrong']}"
        )
    lines += [
        f"timing: Kit start {timing['kit_start_s']} s, env create {timing['env_create_s']} s, reset "
        f"{timing['reset_s']} s; env.step with {bench['render_products']} camera(s): mean "
        f"{bench['env_step_ms_mean']} ms (p95 {bench['env_step_ms_p95']}, {bench['loop_hz']} Hz)",
        f"VRAM (this process): after reset {timing['vram_after_reset_mib']} MiB, peak {timing['vram_peak_mib']} MiB",
    ]
    return "\n".join(lines) + "\n"


def inspect_site(run_dir: Path, base, scenario: Scenario, site: TerrainSite, timing: dict) -> dict:
    """Check the spawned site, measure the render time and save the pictures; returns the checks, fills ``timing``."""
    flight_z = float(base.command_manager.get_term("survey_target").flight_altitude)
    checks = {"flight_z": {"task": round(flight_z, 3), "scenario": round(scenario.flight_z, 3)}}
    stage_checks, people_points = check_stage(scenario, site)
    checks |= stage_checks

    drone = HeldDrone(base)
    timing["bench"] = benchmark(drone, scenario, flight_z)
    timing["vram_after_bench_mib"] = gpu_memory_mib()
    if args_cli.bench_only:
        return checks

    x, y, z = scenario.home
    drone.step_at(x, y, z + 0.8, 4)
    checks |= render_site(run_dir, base.scene.sensors, scenario)
    if args_cli.closeups:
        t0 = time.time()
        rows = render_closeups(run_dir / "closeups", drone, scenario, site, people_points)
        checks["closeups"] = rows
        timing["closeups"] = {"count": len(rows), "seconds": round(time.time() - t0, 1)}
    checks["drone_frames"], timing["drone_frames"] = render_drone_frames(
        run_dir / "drone", drone, scenario, flight_z, people_points
    )
    return checks


def main() -> None:
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401  (registers the tasks)
    from drone_lab.sar.scene import get_spawned_scenario, scenario_for

    overrides = [*hydra_overrides, "physics=isaacsim_physx", f"env.scene.sar_site.spawn.seed={args_cli.seed}"]
    if args_cli.people_style:
        overrides.append(f"env.scene.sar_site.spawn.people_style={args_cli.people_style}")
    # without the simulator there is no --device option
    env_cfg = parse_env_cfg(TASK, device=getattr(args_cli, "device", None) or "cpu", num_envs=1, overrides=overrides)
    run_dir = run_dir_for(args_cli.out, args_cli.seed, args_cli.people_style)
    run_dir.mkdir(parents=True, exist_ok=True)
    site_cfg = env_cfg.scene.sar_site.spawn
    site = TerrainSite(site_cfg.terrain_generator)
    scenario = scenario_for(site_cfg, site)
    print(f"[sar_preview] seed {args_cli.seed}: {len(scenario.objects)} objects {scenario.counts()}")
    save_scenario(run_dir, scenario, site)
    if args_cli.no_sim:
        return

    import gymnasium as gym

    if not args_cli.bench_only:
        add_cameras(env_cfg, site)
    if args_cli.no_camera:
        env_cfg.scene.sar_camera = None
    share_rtx_settings(env_cfg)
    env_cfg.seed = args_cli.seed
    if "kit" not in (args_cli.visualizer or []):
        args_cli.headless = True

    timing: dict = {
        "seed": args_cli.seed,
        "people_style": site_cfg.people_style,
        "bench_only": args_cli.bench_only,
        "antialiasing": args_cli.aa,
    }
    vram = VramMonitor()
    t0 = time.time()
    with launch_simulation(env_cfg, args_cli):
        timing["kit_start_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        env = gym.make(TASK, cfg=env_cfg)
        base = env.unwrapped
        timing["env_create_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        base.reset()
        timing["reset_s"] = round(time.time() - t0, 1)
        timing["vram_after_reset_mib"] = gpu_memory_mib()

        spawned = get_spawned_scenario(SITE)
        matches = spawned is not None and spawned.ground_truth(SITE) == scenario.ground_truth(SITE)
        if spawned is not None and not matches:
            print("[sar_preview] WARNING: the spawned site differs from the CPU one; saving the spawned one")
            scenario = spawned
            save_scenario(run_dir, scenario, site)
        checks = {"scenario_matches_cpu": matches} | inspect_site(run_dir, base, scenario, site, timing)
        vram.stop()
        timing["vram_peak_mib"] = max(mib for _, mib in vram.samples)
        timing["vram_last_mib"] = vram.samples[-1][1]
        timing["vram_samples"] = vram.samples[-200:]
        (run_dir / "checks.json").write_text(json.dumps(checks, indent=1))
        (run_dir / "timing.json").write_text(json.dumps(timing, indent=1))
        summary = make_summary(scenario, checks, timing, run_dir)
        (run_dir / "summary.txt").write_text(summary)
        print(summary, flush=True)
        try:
            env.close()
        except Exception as exc:  # the results are written, so a failing shutdown is only worth a warning
            print(f"[sar_preview] WARNING: env.close() failed ({exc})")


if __name__ == "__main__":
    main()
