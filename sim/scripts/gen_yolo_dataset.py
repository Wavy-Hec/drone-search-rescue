"""Render the images for training the detector: many sites in Isaac Sim, seen by the drone's camera (needs a GPU).

    python scripts/gen_yolo_dataset.py --out ../datasets/drone_sar_yolo_v2/capture    # 2118 frames, about 7 min

Every frame is an RGB image, an instance image and a JSON file; gcs/scripts/seg_to_yolo.py turns them into a YOLO
dataset. A second run goes on where the first one stopped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from drone_lab.sar.camera import SAR_CAMERA, CameraSpec, world_to_pixel
from drone_lab.sar.capture import (
    TERRAIN_LOOKS,
    GroundLook,
    Lighting,
    View,
    crop,
    mission_views,
    padded_spec,
    sample_ground_look,
    sample_lighting,
    sample_views,
    unclipped_boxes,
)
from drone_lab.sar.labels import semantic_label
from drone_lab.sar.people import PEOPLE_STYLES
from drone_lab.sar.scenario import Scenario, ScenarioCfg, TerrainSite

TASK = "DroneLab-SAR-ARL-Robot-1-v0"
SEG = "instance_segmentation"
SITE = "/World/sar"  # the first site; its ground materials serve all others
SITES_ROOT = "/World/dataset_sites"  # the sites after it
SPLITS = ("train", "val", "test")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT.parent / "datasets" / "drone_sar_yolo_v2" / "capture"),
        help="Output folder (default: datasets/drone_sar_yolo_v2/capture in the repository).",
    )
    parser.add_argument(
        "--people_style",
        choices=PEOPLE_STYLES,
        default=ScenarioCfg.people_style,
        help="'natural' (posed victims and responders) or 'tpose' (the characters as they come).",
    )
    # keep seeds below 1000 out of training and validation: the other scripts show those sites
    parser.add_argument("--train_seeds", default="1000-1035", help="Sites for training, e.g. 1000-1003,1010.")
    parser.add_argument("--val_seeds", default="2000-2006", help="Sites for validation.")
    parser.add_argument("--test_seeds", default="0", help="Sites seen as on a mission, along the survey path.")
    parser.add_argument("--frames", type=int, default=45, help="Random views per training or validation site.")
    parser.add_argument("--test_step", type=float, default=2.5, help="Distance between the test views [m].")
    parser.add_argument("--agl", type=float, nargs=2, default=(5.0, 12.0), metavar=("MIN", "MAX"))
    parser.add_argument("--max_tilt", type=float, default=15.0, help="Largest tilt of the camera [deg].")
    parser.add_argument("--pad", type=int, default=160, help="Extra pixels left and right (3/4 of it above and below).")
    parser.add_argument("--warmup", type=int, default=2, help="Env steps at a view before the frame is read.")
    parser.add_argument("--settle", type=int, default=12, help="Env steps after a site is spawned.")
    parser.add_argument("--rng_seed", type=int, default=0, help="Seed of the views, lights and ground looks.")
    parser.add_argument("--fixed_look", action="store_true", help="Light and ground of the missions everywhere.")
    add_launcher_args(parser)
    return parser.parse_known_args()


def parse_seeds(text: str) -> list[int]:
    """``"1000-1003,1010"`` -> ``[1000, 1001, 1002, 1003, 1010]``."""
    seeds: list[int] = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def check_plan(plan: dict[str, list[int]], out: Path, people_style: str) -> None:
    """Stop if a site is in two splits or if ``out`` holds frames with other people."""
    seen: dict[int, str] = {}
    for split, seeds in plan.items():
        for seed in seeds:
            if seed in seen:
                sys.exit(f"[gen_yolo_dataset] seed {seed} is in both {seen[seed]} and {split}")
            seen[seed] = split
    for path in sorted(out.glob("*/seed_*.json")):
        style = json.loads(path.read_text()).get("people_style", "tpose")  # the first captures do not say it
        if style != people_style:
            sys.exit(f"[gen_yolo_dataset] {path} has {style} people, not {people_style}: use another --out")


class SiteRenderer:
    """Swaps sites, light and ground in a running simulator, holds the drone at a view and reads its camera."""

    def __init__(self, base, site_cfg, pad: tuple[int, int], warmup: int, settle: int):
        import torch

        from drone_lab.sar.scene import get_spawned_scenario

        self.base = base
        self.site_cfg = site_cfg
        self.pad = pad
        self.warmup = warmup
        self.settle = settle
        self.device = base.device
        self.no_action = torch.zeros(1, base.action_manager.total_action_dim, device=self.device)
        self.at_rest = torch.zeros(1, 6, device=self.device)
        self.env_ids = torch.tensor([0], device=self.device)
        self.objects_root = f"{SITE}/objects"
        self.scenario: Scenario = get_spawned_scenario(SITE)
        self.light: Lighting | None = None

    def step_at(self, view: View, steps: int) -> None:
        import torch

        import isaaclab.utils.math as math_utils

        angles = [torch.tensor([v], device=self.device) for v in (view.roll, view.pitch, view.yaw)]
        position = torch.tensor([[view.x, view.y, view.z]], device=self.device, dtype=torch.float32)
        pose = torch.cat([position, math_utils.quat_from_euler_xyz(*angles)], dim=-1)
        robot = self.base.scene["robot"]
        for _ in range(steps):
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=self.env_ids)
            robot.write_root_velocity_to_sim_index(root_velocity=self.at_rest, env_ids=self.env_ids)
            self.base.step(self.no_action)

    def load_site(self, seed: int) -> None:
        """Replace the objects with those of another seed. The terrain and its materials stay."""
        import isaaclab.sim as sim_utils

        from drone_lab.sar.scene import get_spawned_scenario, spawn_sar_site

        x, y, z = self.scenario.home
        if seed != self.scenario.cfg.seed:
            sim_utils.delete_prim(self.objects_root)
            self.objects_root = f"{SITES_ROOT}/seed_{seed:04d}"
            spawn_sar_site(self.objects_root, self.site_cfg.replace(seed=seed, ground_materials=False))
            self.scenario = get_spawned_scenario(self.objects_root)
        self.step_at(View(x, y, z + 8.0, 0.0, 0.0, 0.0, 8.0, "site"), self.settle)

    def set_lighting(self, light: Lighting) -> None:
        if light == self.light:
            return
        from pxr import Gf, UsdLux

        import isaaclab.sim as sim_utils

        from drone_lab.sar.scene import sun_light_cfg

        stage = sim_utils.get_current_stage()
        sun, sky = stage.GetPrimAtPath("/World/sunLight"), stage.GetPrimAtPath("/World/skyLight")
        rot = sun_light_cfg(light.sun_intensity, light.sun_elevation_deg, light.sun_azimuth_deg).init_state.rot
        sim_utils.standardize_xform_ops(sun, orientation=rot)
        UsdLux.DistantLight(sun).GetIntensityAttr().Set(light.sun_intensity)
        UsdLux.DistantLight(sun).GetColorAttr().Set(Gf.Vec3f(*light.sun_color))
        half = 0.5 * math.radians(light.sky_rotation_deg)
        sim_utils.standardize_xform_ops(sky, orientation=(0.0, 0.0, math.sin(half), math.cos(half)))
        UsdLux.DomeLight(sky).GetIntensityAttr().Set(light.sky_intensity)
        self.light = light

    def set_ground_look(self, look: GroundLook) -> None:
        from pxr import Sdf, UsdGeom, UsdShade

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        terrain = sim_utils.get_first_matching_child_prim(
            self.site_cfg.terrain_prim_path, lambda p: p.GetTypeName() == "Mesh"
        )
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(terrain)):
            part = subset.GetPrim().GetName().removeprefix("ground_")
            if part in look.materials:
                material = UsdShade.Material(stage.GetPrimAtPath(f"{SITE}/Looks/ground_{look.materials[part]}"))
                binding = UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
                binding.Bind(material, UsdShade.Tokens.strongerThanDescendants)
        for name in TERRAIN_LOOKS:
            shader = UsdShade.Shader(stage.GetPrimAtPath(f"{SITE}/Looks/ground_{name}/Shader"))
            if not shader:
                continue
            shader.CreateInput("albedo_brightness", Sdf.ValueTypeNames.Float).Set(look.albedo_brightness(name))
            scale = look.scaled_texture(name)
            shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set((scale, scale))

    def capture(self, view: View) -> dict:
        """The mission camera's image and instance ids at ``view``, and the full boxes of the objects its edge cuts."""
        from drone_lab.sar.scene import read_camera

        self.step_at(view, self.warmup)
        frame = read_camera(self.base.scene.sensors["sar_camera"], 0, ("rgb", SEG))
        seg = frame[SEG].astype(np.int64)
        classes = instance_classes(frame["info"])
        return {
            "rgb": np.ascontiguousarray(crop(frame["rgb"], *self.pad)),
            "seg": np.ascontiguousarray(crop(seg, *self.pad)),
            "info": frame["info"],
            "unclipped": {i: box for i, box in unclipped_boxes(seg, *self.pad).items() if classes.get(i)},
            "pos_w": frame["pos_w"],
            "quat_w_ros": frame["quat_w_ros"],
            "K": frame["K"],
        }


def instance_classes(info: dict) -> dict[int, str | None]:
    """Class of every instance id in the image, None for unlabelled ones."""
    return {int(k): semantic_label(v) for k, v in (info.get("idToSemantics") or {}).items()}


def check_labels(frame: dict, scenario: Scenario, pad: tuple[int, int]) -> tuple[int, list[str], list[str]]:
    """Compare the class at the centre of every visible object with the scenario.

    Returns the number of matches, the objects with another class at their centre, and the instances that lie on the
    centres of several objects. The simulator gives no prim paths for objects spawned after the camera, so only the
    position can tell which object an instance is. A few mismatches in a thousand are normal: objects that touch in
    the image hide each other's centres.
    """
    objects = scenario.labeled()
    centers = np.array([o.center for o in objects])
    uv, depth = world_to_pixel(centers, frame["pos_w"], frame["quat_w_ros"], frame["K"])
    classes = instance_classes(frame["info"])
    seg = frame["seg"]
    owners: dict[int, list[str]] = {}
    matches, wrong = 0, []
    for obj, (u, v), d in zip(objects, uv, depth, strict=True):
        if d <= 0:
            continue
        col, row = math.floor(u) - pad[0], math.floor(v) - pad[1]
        if not (0 <= row < seg.shape[0] and 0 <= col < seg.shape[1]):
            continue
        instance = int(seg[row, col])
        label = classes.get(instance)
        if label is None:  # hidden by a tree, or a gap in a pallet
            continue
        owners.setdefault(instance, []).append(obj.name)
        if label == obj.category:
            matches += 1
        else:
            wrong.append(f"{obj.name}:{label}")
    merged = [f"{i}:{'+'.join(names)}" for i, names in owners.items() if len(names) > 1]
    return matches, wrong, merged


def write_frame(folder: Path, key: str, frame: dict, record: dict) -> None:
    from PIL import Image

    if int(frame["seg"].max()) > np.iinfo(np.uint16).max:
        raise ValueError(f"{key}: instance ids do not fit in a 16-bit PNG")
    Image.fromarray(frame["rgb"]).save(folder / f"rgb_{key}.png", compress_level=3)
    Image.fromarray(frame["seg"].astype(np.uint16)).save(folder / f"instance_{key}.png", compress_level=3)
    meta = {
        "idToLabels": frame["info"].get("idToLabels") or {},
        "idToSemantics": frame["info"].get("idToSemantics") or {},
        "bboxUnclipped": {str(i): list(b) for i, b in frame["unclipped"].items()},
        **record,
        "camera_pos_w": [round(float(v), 4) for v in frame["pos_w"]],
        "camera_quat_w_ros_xyzw": [round(float(v), 6) for v in frame["quat_w_ros"]],
    }
    (folder / f"instance_{key}.json").write_text(json.dumps(meta, separators=(",", ":")))


def render_site(renderer: SiteRenderer, site: TerrainSite, split: str, seed: int, folder: Path, args) -> int:
    """Render all frames of one site; returns how many. The file seed_<N>.json comes last and marks it as done."""
    rng_views, rng_light, rng_look = (np.random.default_rng([args.rng_seed, seed, k]) for k in range(3))
    mission = split == "test"
    fixed_look = mission or args.fixed_look
    t0 = time.time()
    renderer.load_site(seed)
    spawn_s = time.time() - t0
    scenario = renderer.scenario
    look = GroundLook() if fixed_look else sample_ground_look(rng_look)
    renderer.set_ground_look(look)
    if mission:
        views = mission_views(scenario, site, args.test_step, rng_views)
    else:
        views = sample_views(scenario, site, args.frames, rng_views, agl=tuple(args.agl), max_tilt_deg=args.max_tilt)

    t0 = time.time()
    matches, wrong, merged = 0, [], []
    for k, view in enumerate(views):
        light = Lighting() if fixed_look else sample_lighting(rng_light)
        renderer.set_lighting(light)
        frame = renderer.capture(view)
        key = f"s{seed:04d}_{k:03d}"
        record = {"seed": seed, "split": split, "view": view.to_dict(), "light": light.to_dict()}
        write_frame(folder, key, frame, record)
        ok, bad, both = check_labels(frame, scenario, renderer.pad)
        matches += ok
        wrong += [f"{key}:{b}" for b in bad]
        merged += [f"{key}:{b}" for b in both]
    render_s = time.time() - t0
    seconds_per_frame = render_s / max(1, len(views))
    meta = {
        "seed": seed,
        "split": split,
        "people_style": scenario.cfg.people_style,
        "frames": len(views),
        "views": "mission path" if mission else f"{args.frames} random",
        "objects": {k: v for k, v in scenario.counts().items() if v},
        "ground_look": look.to_dict(),
        "centres_checked": matches + len(wrong),
        "class_matches": matches,
        "class_mismatches": wrong[:50],
        "merged_instances": merged[:50],
        "spawn_s": round(spawn_s, 1),
        "render_s": round(render_s, 1),
        "seconds_per_frame": round(seconds_per_frame, 3),
    }
    (folder / f"seed_{seed:04d}.json").write_text(json.dumps(meta, indent=1))
    print(
        f"[gen_yolo_dataset] {split} seed {seed}: {len(views)} frames, object centres {matches} with the "
        f"right class / {len(wrong)} wrong / {len(merged)} merged, look {look.name}, "
        f"spawn {spawn_s:.1f} s, {seconds_per_frame:.2f} s/frame",
        flush=True,
    )
    return len(views)


def make_env_cfg(args, hydra_overrides: list[str], first_seed: int, camera: CameraSpec):
    """The mission's task with another camera, starting with the site of ``first_seed``."""
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401  (registers the tasks)
    from drone_lab.sar.scene import sar_camera_cfg

    overrides = [
        *hydra_overrides,
        "physics=isaacsim_physx",
        f"env.scene.sar_site.spawn.seed={first_seed}",
        f"env.scene.sar_site.spawn.people_style={args.people_style}",
    ]
    env_cfg = parse_env_cfg(TASK, device=args.device or "cpu", num_envs=1, overrides=overrides)
    env_cfg.scene.sar_camera = sar_camera_cfg(camera, data_types=("rgb", SEG))
    for name in list(vars(env_cfg.terminations)):  # the drone is placed, not flown: nothing may reset it
        setattr(env_cfg.terminations, name, None)
    env_cfg.seed = args.rng_seed
    return env_cfg


def main() -> None:
    args, hydra_overrides = parse_args()
    out = Path(args.out).expanduser().resolve()
    plan = {
        "train": parse_seeds(args.train_seeds),
        "val": parse_seeds(args.val_seeds),
        "test": parse_seeds(args.test_seeds),
    }
    check_plan(plan, out, args.people_style)
    todo = [(split, s) for split in SPLITS for s in plan[split] if not (out / split / f"seed_{s:04d}.json").exists()]
    if not todo:
        print(f"[gen_yolo_dataset] every site is already in {out}")
        return
    for split in SPLITS:
        (out / split).mkdir(parents=True, exist_ok=True)

    import gymnasium as gym

    from isaaclab.app import launch_simulation

    # a wider image with the mission camera in its centre: the margin shows how much of a cut object lies outside
    pad = (args.pad, round(args.pad * SAR_CAMERA.height / SAR_CAMERA.width))
    render_spec = padded_spec(SAR_CAMERA, *pad)
    env_cfg = make_env_cfg(args, hydra_overrides, todo[0][1], render_spec)
    args.headless = True

    t_start = time.time()
    frames = dict.fromkeys(SPLITS, 0)
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK, cfg=env_cfg)
        base = env.unwrapped
        base.reset()
        print(f"[gen_yolo_dataset] simulator ready in {time.time() - t_start:.0f} s; {len(todo)} sites to render")
        site_cfg = env_cfg.scene.sar_site.spawn
        site = TerrainSite(site_cfg.terrain_generator)
        renderer = SiteRenderer(base, site_cfg, pad, args.warmup, args.settle)
        for split, seed in todo:
            frames[split] += render_site(renderer, site, split, seed, out / split, args)
        summary = {
            "task": TASK,
            "people_style": args.people_style,
            "seeds": plan,
            "frames_this_run": frames,
            "frames_per_site": args.frames,
            "test_step_m": args.test_step,
            "agl_m": list(args.agl),
            "max_tilt_deg": args.max_tilt,
            "render_px": [render_spec.width, render_spec.height],
            "crop_px": [SAR_CAMERA.width, SAR_CAMERA.height],
            "warmup_steps": args.warmup,
            "fixed_look": args.fixed_look,
            "rng_seed": args.rng_seed,
            "wall_s": round(time.time() - t_start, 1),
        }
        (out / "capture.json").write_text(json.dumps(summary, indent=1))
        print(f"[gen_yolo_dataset] {frames} frames in {time.time() - t_start:.0f} s -> {out}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
