"""Rescue finale: a quadruped gets the drone's map and pins, plans a safe route over the rubble, walks to a person.

1. **Map and pins:** the drone mission's report (``--report``: a ``drone_gcs`` report directory with
   ``maps/elevation_*.npy`` and ``detections.json``, or a ``drone_lab`` survey run with ``elevation_map.npy``), or
   ``--elevation`` + ``--grid``. Without a report the planner uses the ground truth: the exact terrain the simulator
   builds and the people and props of the dressed SAR site (``--sar_seed``, default 0: the mission's demo site).
   A survey map covers the surveyed terrain only: when the start (the landing pad on the flat border) lies off it,
   the site's flat apron is added around the map (``--no_apron``: the start moves onto the map edge instead).
2. **Plan (CPU):** slope / step / roughness traversability with the robot's limits + object footprints +
   robot-radius inflation, then cost-weighted A* with start/goal snapping and smoothing (``drone_lab.teaming``).
   With a ``drone_gcs`` report that has a surface map (``maps/surface_max.npy``, from the camera's depth), anything
   standing more than ``--obstacle_height`` above the terrain map is a no-go area too, pinned or not
   (``--no_surface_obstacles``: the pins only). The default robot's route ends in the final approach: a straight
   leg to a stop 1 m from the person, beside them and facing them (``--standoff S``: S m, for any robot;
   ``drone_lab.teaming.approach``). Where no stop passes its rules, with ``--standoff 0`` and for the other two
   robots unless ``--standoff`` is given, it ends at the free cell nearest the person. Writes ``plan.png`` and
   ``plan.json``. ``--plan_only`` stops here (no simulator). ``--tour [N]`` plans one route past the N nearest
   reachable people instead (all of them without N), in the cheapest order, every leg to the free cell nearest its
   person, writes ``tour.png``, ``tour.json`` and ``tour_legs.sh`` (one command per leg, to walk them one after
   another) and stops there too.
3. **Walk (GPU):** ``--robot custom_rubble`` (default): the custom quadruped (``quadruped_lab``) with sphere feet and
   its rubble policy (the converted 2.x height-scan policy, fine-tuned) on Isaac Sim PhysX, the drone mission's
   backend; ``--robot custom``: the same robot with the converted 2.x policy, also on PhysX; ``--robot go2``: the
   Unitree Go2 with Isaac Lab's rough-terrain policy on Newton (the fallback). The rescue task puts the robot on the
   same seeded terrain and SAR site and replaces its velocity command with pure pursuit on the route. After a fall
   the robot respawns where it fell (up to ``--retries`` times).
4. **The robot's own sensing** (off unless asked for): ``--replan`` gives the robot a range sensor of its own (the
   policy's height scanner sees only the terrain) and a map of what it sees, fused with the drone's; when the route
   ahead gets blocked, it plans again from where it is. ``--localize`` makes the follower (and the map) use a pose
   estimate instead of the simulator's true pose: odometry with drift, corrected by matching the height scan
   against the drone's elevation map and, with a report's surface map, the range sensor's hits on what stands on
   the ground against the surface map's obstacles (``--localize odometry``: odometry alone; ``--no_object_match``:
   the height scan alone). See ``drone_lab.teaming.onboard``.
5. **Outputs** (``runs/<out>/``): ``plan.png``, ``plan.json``, ``walk.csv``, ``walk.png``, ``summary.json`` /
   ``summary.txt`` (success, time, path lengths, falls, the closest object, how each robot stopped next to the
   person, ...), and with ``--video``
   ``rescue.mp4``: a title card with the plan, the follow-cam walk with a minimap and a HUD, and an end card with
   the result; plus ``rescue_share.mp4``, a ~5x smaller copy for sharing. With ``--replan`` / ``--localize`` also
   ``sensing.png`` (robot 0's own map, its new routes, its pose error) and their results in the summary.

Examples (env_isaaclab, from the project root)::

    python scripts/rescue_finale.py --plan_only                                 # CPU: plan on the ground truth
    python scripts/rescue_finale.py --plan_only --sar_seed 2                    # CPU: stop 1 m away, facing them
    python scripts/rescue_finale.py --plan_only --sar_seed 2 --standoff 0       # CPU: stop at the nearest free cell
    python scripts/rescue_finale.py --tour 4 --out tour                         # CPU: one route past 4 people
    python scripts/rescue_finale.py --video --out finale                        # walk it, follow-cam video
    python scripts/rescue_finale.py --num_envs 8 --out finale_x8                # 8 robots at once: success rate
    python scripts/rescue_finale.py --report <drone_gcs report dir> --video     # plan on the drone's map + pins
    python scripts/rescue_finale.py --robot go2 --video --out finale_go2       # the Go2 fallback (Newton)
    python scripts/rescue_finale.py --report <report> --replan --localize       # its own map, route and pose

Trailing ``key=value`` tokens are Hydra overrides of the task config, e.g.
``env.commands.base_velocity.lateral_gain=0.8`` (the cruise speed and the look-ahead have options of their own,
``--speed`` and ``--lookahead``, which the script sets after the overrides).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# this project's package, and the custom quadruped's from the same repository (its rubble policy and the robot with
# sphere feet), ahead of any other installed copy of quadruped_lab
for _src in (PROJECT_ROOT.parent / "quadruped" / "src", PROJECT_ROOT / "src"):
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from isaaclab.app import add_launcher_args, launch_simulation

from drone_lab.teaming.robots import ROBOTS, RobotProfile

DEFAULT_START = (-23.0, -18.0)
DEFAULT_GOAL = (-4.5, -12.5)
GOAL_BAND_M = (15.0, 25.0)
"""Straight-line distance from the start of the person picked by default [m] (a walk of a good demo length)."""

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--robot",
    choices=tuple(ROBOTS),
    default=next(iter(ROBOTS)),
    help="Ground robot: 'custom_rubble' = the custom quadruped with sphere feet and its rubble policy (Isaac Sim "
    "PhysX), 'custom' = the same robot with the converted 2.x policy (PhysX), 'go2' = the Go2 fallback on Newton.",
)
src = parser.add_argument_group("map and pins")
src.add_argument(
    "--report",
    "--run",
    dest="report",
    type=str,
    default=None,
    help="Drone mission report: drone_gcs report directory (maps/ + detections.json) or drone_lab survey run "
    "(elevation_map.npy).",
)
src.add_argument("--elevation", type=str, default=None, help="Elevation .npy (with --grid or a grid JSON next to it).")
src.add_argument("--grid", type=str, default=None, help="Grid JSON for --elevation (map_meta.json / grid.json).")
src.add_argument("--gcs_layer", choices=("mean", "max", "min"), default="mean", help="drone_gcs elevation layer.")
src.add_argument(
    "--pins",
    type=str,
    default=None,
    help="Pins JSON (drone_gcs detections.json, {'pins': [...]} or a list); default: the report's detections.json "
    "or pins.json, else the SAR site's ground truth.",
)
src.add_argument("--all_pins", action="store_true", help="Also use unconfirmed pins.")
src.add_argument(
    "--ground_truth",
    action="store_true",
    help="Plan on the terrain ground truth (the default when no --report / --elevation is given).",
)
src.add_argument(
    "--sar_seed",
    type=int,
    default=0,
    help="Seed of the dressed SAR site the drone flew over (default 0, the mission's demo site): spawned in the "
    "simulator; its ground truth gives the pins and the landing pad when there is no report, and checks the "
    "drone's pin of the person when there is one.",
)
src.add_argument(
    "--plain_terrain", action="store_true", help="No SAR site: the bare survey terrain with one person at the goal."
)
src.add_argument("--resolution", type=float, default=0.25, help="Ground-truth cell size [m].")
src.add_argument(
    "--no_apron",
    action="store_true",
    help="Plan on the drone map alone. By default, when the start (e.g. the landing pad on the flat border) lies "
    "off a drone map, the site's flat apron around the surveyed terrain is added to the map; with this flag the "
    "start moves onto the map edge instead.",
)
src.add_argument(
    "--obstacle_height",
    type=float,
    default=0.2,
    metavar="H",
    help="Anything the drone's camera saw standing more than this above the terrain map is a no-go area [m] "
    "(drone_gcs reports with a surface map, maps/surface_max.npy).",
)
src.add_argument(
    "--no_surface_obstacles",
    action="store_true",
    help="Do not use the report's surface map: obstacles come from the pins only.",
)
plan_g = parser.add_argument_group("plan")
plan_g.add_argument(
    "--start",
    type=float,
    nargs=2,
    default=None,
    metavar=("X", "Y"),
    help=f"Robot start [m] (default: the landing pad, else {DEFAULT_START}).",
)
plan_g.add_argument(
    "--goal",
    type=float,
    nargs=2,
    default=None,
    metavar=("X", "Y"),
    help="Person to reach [m] (default: a person pin, see --goal_pin).",
)
plan_g.add_argument(
    "--goal_pin",
    type=str,
    default=None,
    help="Pin id of the person to reach (default: a person {:g}-{:g} m from the start, lying ones first, the one "
    "nearest 20 m first; the next one if unreachable).".format(*GOAL_BAND_M),
)
plan_g.add_argument(
    "--max_goal_snap",
    type=float,
    default=2.5,
    help="The robot must get within this distance of the person's centre [m]; a person who cannot be reached that "
    "close counts as unreachable (the default selection then tries the next one).",
)
plan_g.add_argument(
    "--standoff",
    type=float,
    default=None,
    metavar="S",
    help="Stop S m from the person, beside them and facing their centre, at the end of a straight leg (0: at the "
    "free cell nearest them, wherever it is and facing wherever the robot came from; default: "
    + ", ".join(f"{p.stand_off_m:g} for {key}" for key, p in ROBOTS.items())
    + "). S counts from the person's planning footprint: the exact outline on the ground truth, the pose-sized "
    "circle of a drone pin. A stop must pass its rules (the ground at the stop and along the leg, a free leg the "
    "robot can reach, the turn onto it): where none does S m out, the stop lies on the nearest ring further out that "
    "has one, 0.25 m apart and a margin inside --max_goal_snap, and where none does at all the route ends as with "
    "0. A tour stops as with 0: --tour takes no S above 0.",
)
plan_g.add_argument(
    "--person_pose",
    choices=("lying", "standing"),
    default="lying",
    help="Pose of a person whose pin has none (sets the footprint radius; on the plain terrain also the pose).",
)
plan_g.add_argument("--max_slope", type=float, default=None, help="Steepest walkable slope [deg] (robot default).")
plan_g.add_argument(
    "--max_climb",
    type=float,
    default=None,
    help="Steepest slope the robot may walk up [deg]; steeper ground only down or across (robot default; at or "
    "above --max_slope: the same limit both ways).",
)
plan_g.add_argument("--max_step", type=float, default=None, help="Highest walkable step [m] (robot default).")
plan_g.add_argument("--max_roughness", type=float, default=None, help="Roughest ground [m RMS] (robot default).")
plan_g.add_argument("--robot_radius", type=float, default=None, help="Clearance of the robot centre [m].")
plan_g.add_argument(
    "--cross_slope_weight",
    type=float,
    default=None,
    help="Cost weight of walking across a slope (robot default; 0 = the cost does not depend on the direction).",
)
plan_g.add_argument("--plan_only", action="store_true", help="Plan, write plan.png / plan.json and stop (CPU only).")
plan_g.add_argument(
    "--tour",
    type=int,
    nargs="?",
    const=0,
    default=None,
    metavar="N",
    help="Plan one route from the start past the N reachable people nearest to it (straight line; no N or 0: all of "
    "them), in the order with the lowest total cost. Writes tour.png, tour.json and tour_legs.sh (one command per "
    "leg) and stops (CPU only, like --plan_only).",
)
plan_g.add_argument(
    "--tour_footprints",
    action="store_true",
    help="Give every person the pose-sized footprint of a goal, as --tour does: the commands of tour_legs.sh pass it, "
    "so each leg is planned on the map of the tour.",
)
walk_g = parser.add_argument_group("walk")
walk_g.add_argument("--task", type=str, default=None, help="Rescue task id (default: the robot's).")
walk_g.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Locomotion policy: RSL-RL checkpoint (model_*.pt) or TorchScript (exported/policy.pt); default: the robot's.",
)
walk_g.add_argument(
    "--physics",
    dest="physics_backend",
    choices=("newton_mjwarp", "isaacsim_physx"),
    default=None,
    help="Physics backend (default: the one the robot's policy walks on).",
)
walk_g.add_argument("--speed", type=float, default=None, help="Cruise speed [m/s] (policy range 0..1).")
walk_g.add_argument(
    "--lookahead",
    type=float,
    default=None,
    help="Pure-pursuit look-ahead [m]; the legs of the final approach are planned for it (--standoff).",
)
walk_g.add_argument(
    "--retries", type=int, default=2, help="Falls allowed (respawn where it fell); 0 = stop at the first."
)
walk_g.add_argument("--max_time", type=float, default=None, help="Give up after this much sim time [s].")
walk_g.add_argument("--hold", type=float, default=2.0, help="Keep recording this long after arriving [s].")
walk_g.add_argument(
    "--success_radius",
    type=float,
    default=2.5,
    metavar="R",
    help="A strict success ends within this distance of the nearest real person's centre [m] (and arrived, held "
    "for --hold and did not fall after arriving).",
)
walk_g.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Robots walking the same route at once (small spawn jitter; the video follows robot 0).",
)
walk_g.add_argument("--seed", type=int, default=0, help="Environment seed.")
sense_g = parser.add_argument_group("the robot's own sensing (walk only; off by default)")
sense_g.add_argument(
    "--replan",
    action="store_true",
    help="Map with the robot's own range sensor (a sensor of its own on the trunk; the policy is unchanged) and plan "
    "again from where it is when what it sees blocks the route ahead.",
)
sense_g.add_argument(
    "--localize",
    nargs="?",
    const="map",
    default=None,
    choices=("map", "odometry"),
    help="Steer (and map) by a pose estimate instead of the true pose: odometry with drift, corrected by matching the "
    "height scan against the drone's elevation map and, with a report's surface map, the range sensor's hits on what "
    "stands on the ground against its obstacles ('map', the default), or odometry alone ('odometry').",
)
sense_g.add_argument(
    "--no_object_match",
    action="store_true",
    help="With --localize map: correct the odometry by the height scan alone, not by the range sensor's hits against "
    "the surface map's obstacles too.",
)
sense_g.add_argument(
    "--odometry_drift",
    type=float,
    default=1.0,
    metavar="F",
    help="Scale of the odometry's drift with --localize (1: speeds about 3 %% off and a gyroscope bias of about "
    "0.2 deg/s per robot, plus noise; 0: perfect odometry).",
)
vid_g = parser.add_argument_group("video")
vid_g.add_argument("--video", dest="record_video", action="store_true", help="Record runs/<out>/rescue.mp4.")
vid_g.add_argument("--camera", choices=("follow", "overview"), default="follow", help="Video camera.")
vid_g.add_argument("--video_fps", type=int, default=25, help="Playback frame rate (25 = real time with stride 2).")
vid_g.add_argument("--video_stride", type=int, default=2, help="Capture every N-th 0.02 s policy step.")
vid_g.add_argument("--video_size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
vid_g.add_argument("--no_cards", action="store_true", help="No title / end cards in the video.")
parser.add_argument("--out", type=str, default=None, help="Run name under runs/ (or a path).")
parser.add_argument("--theme", choices=("light", "dark"), default="light", help="Figure theme.")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()
if args_cli.standoff is None:  # not given: the robot's own stop; a tour stops at the free cell nearest each person
    args_cli.standoff = 0.0 if args_cli.tour is not None else ROBOTS[args_cli.robot].stand_off_m

"""Rest everything follows."""

import json
import math
import shlex
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

import numpy as np

from drone_lab.teaming.approach import ApproachCfg, plan_approach
from drone_lab.teaming.inputs import (
    DEFAULT_FOOTPRINT_RADII,
    Pin,
    carry_to_grid,
    extend_with_apron,
    footprints_from_pins,
    ground_truth_elevation,
    infer_person_poses,
    load_elevation,
    load_pins,
    load_surface,
    on_map,
    pins_from_data,
    select_goal_pin,
    surface_obstacles,
    survey_site_bounds,
)
from drone_lab.teaming.outcome import (
    CONTACT_DISTANCE_M,
    approach_walk_metrics,
    closest_approach,
    contacts,
    falls_after,
    object_outlines,
    strict_success,
)
from drone_lab.teaming.planner import PlanResult, plan_path
from drone_lab.teaming.replan import PlanFn
from drone_lab.teaming.tour import TourResult, plan_tour
from drone_lab.teaming.traversability import Footprint, TraversabilityCfg, TraversabilityMap, compute_traversability

VIEWER_CAMERA = "/OmniverseKit_Persp"
"""Camera prim of the Kit visualizer: the window's viewport and the video recorder."""

PERSON_RADIUS = {"lying": 1.2, "standing": 0.7}
"""Footprint radius of a person without an exact outline (a drone pin), by pose [m]: the body and outstretched arms
(1.8 m long lying, 1.7 m from hand to hand) plus about 0.3 m for the pin's error."""

LEG_OPTIONS = {
    "--robot": "robot",
    "--report": "report",
    "--elevation": "elevation",
    "--grid": "grid",
    "--gcs_layer": "gcs_layer",
    "--pins": "pins",
    "--all_pins": "all_pins",
    "--ground_truth": "ground_truth",
    "--sar_seed": "sar_seed",
    "--plain_terrain": "plain_terrain",
    "--resolution": "resolution",
    "--no_apron": "no_apron",
    "--obstacle_height": "obstacle_height",
    "--no_surface_obstacles": "no_surface_obstacles",
    "--max_goal_snap": "max_goal_snap",
    "--person_pose": "person_pose",
    "--max_slope": "max_slope",
    "--max_climb": "max_climb",
    "--max_step": "max_step",
    "--max_roughness": "max_roughness",
    "--robot_radius": "robot_radius",
    "--cross_slope_weight": "cross_slope_weight",
    "--task": "task",
    "--checkpoint": "checkpoint",
    "--physics": "physics_backend",
    "--speed": "speed",
    "--lookahead": "lookahead",
}
"""The map, plan and robot options (flag -> its name in ``args_cli``) a tour hands on to the command of each leg."""
LEG_PATH_OPTIONS = ("--report", "--elevation", "--grid", "--pins", "--checkpoint")
"""The :data:`LEG_OPTIONS` that name a file or a folder: written as absolute paths, so the legs run from anywhere."""


def log(msg: str) -> None:
    print(f"[rescue] {msg}", flush=True)


def resolve_run_dir(out: str | None) -> Path:
    if out and ("/" in out or out.startswith("~")):
        return Path(out).expanduser().resolve()
    return PROJECT_ROOT / "runs" / (out or f"{datetime.now():%Y%m%d_%H%M%S}_rescue")


def robot_profile() -> RobotProfile:
    """The selected robot, with the command-line overrides of its task, policy and physics applied."""
    base = ROBOTS[args_cli.robot]
    return replace(
        base,
        task=args_cli.task or base.task,
        checkpoint=args_cli.checkpoint or base.checkpoint,
        physics=args_cli.physics_backend or base.physics,
        cruise_speed=args_cli.speed if args_cli.speed is not None else base.cruise_speed,
        lookahead_m=args_cli.lookahead if args_cli.lookahead is not None else base.lookahead_m,
    )


def onboard_cfg():
    """What the robots sense for themselves in the walk, from the command line (``--replan``, ``--localize``)."""
    from drone_lab.teaming.localization import LocalizerCfg, ObjectMatchCfg, OdometryDriftCfg
    from drone_lab.teaming.onboard import OnboardCfg
    from drone_lab.teaming.online_map import RobotMapCfg
    from drone_lab.teaming.replan import ReplanCfg

    a = args_cli
    return OnboardCfg(
        replan=a.replan,
        localize=a.localize,
        match_objects=not a.no_object_match,
        map=RobotMapCfg(obstacle_height_m=a.obstacle_height),
        replanning=ReplanCfg(max_goal_snap_m=a.max_goal_snap),
        drift=OdometryDriftCfg().scaled(a.odometry_drift),
        localizer=LocalizerCfg(objects=ObjectMatchCfg(min_height_m=a.obstacle_height)),
        seed=a.seed,
    )


def matches_objects(ctx: dict) -> bool:
    """Whether the pose estimate also matches the range sensor's hits against the surface map's obstacle cells
    (``--localize map`` with a surface map, unless ``--no_object_match``): the walk then needs the range sensor."""
    return args_cli.localize == "map" and not args_cli.no_object_match and ctx["obstacles"] is not None


# ------------------------------------------------------------------------------------------------------ plan
def site_ground_truth(seed: int) -> dict:
    """Ground truth of the dressed SAR site of ``seed`` (CPU; the same objects the simulator spawns)."""
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    return scenario_for(SarSiteCfg(seed=seed)).ground_truth()


def report_pins_file(report: str) -> Path | None:
    """The pins file of a drone report directory (drone_gcs ``detections.json`` or ``pins.json``), if any."""
    for name in ("detections.json", "pins.json"):
        path = Path(report).expanduser() / name
        if path.is_file():
            return path
    return None


def goal_candidates(pins: list[Pin], start: np.ndarray) -> list[Pin]:
    """Person pins in the order the default selection tries them: within :data:`GOAL_BAND_M` of the start first,
    lying people first, then by how close their distance is to 20 m."""
    lo, hi = GOAL_BAND_M

    def key(p: Pin) -> tuple[bool, bool, float]:
        d = float(np.linalg.norm(p.xy - start))
        return (not lo <= d <= hi, not p.pose.startswith("lying"), abs(d - 0.5 * (lo + hi)))

    return sorted((p for p in pins if p.label == "person"), key=key)


def goal_footprints(pins: list[Pin], goal_pins: Sequence[Pin]) -> list[Footprint]:
    """Object footprints for planning to ``goal_pins`` (one person, or the people of a tour); a goal person without
    an outline gets a pose-sized circle."""
    footprints = footprints_from_pins(pins, radii={"person": DEFAULT_FOOTPRINT_RADII["person"]})
    for goal_pin in goal_pins:
        if goal_pin.polygon is None:
            footprints = [f for f in footprints if not (abs(f.x - goal_pin.x) < 1e-6 and abs(f.y - goal_pin.y) < 1e-6)]
            pose = "lying" if (goal_pin.pose or args_cli.person_pose).startswith("lying") else "standing"
            footprints.append(Footprint(goal_pin.x, goal_pin.y, PERSON_RADIUS[pose], "person (goal)"))
    return footprints


def goal_footprint(footprints: Sequence[Footprint], goal_pin: Pin) -> Footprint:
    """``goal_pin``'s entry of :func:`goal_footprints`: the exact outline of a ground-truth person, the pose-sized
    circle of a pin without one."""
    for f in reversed(footprints):  # a pin's pose-sized circle comes last
        if abs(f.x - goal_pin.x) < 1e-6 and abs(f.y - goal_pin.y) < 1e-6:
            return f
    raise ValueError(f"no footprint of {goal_pin.label} {goal_pin.id} among the {len(footprints)} footprints")


def approach_settings() -> ApproachCfg | None:
    """The final approach ``--standoff`` asks for (not given: the robot's own
    :attr:`~drone_lab.teaming.robots.RobotProfile.stand_off_m`, and 0 on a tour); None for 0 (the route ends at the
    free cell nearest the person). The leg lengths follow the walk's look-ahead (``--lookahead``): the follower
    stops at the line across a leg only when the leg is at least that long."""
    if not args_cli.standoff > 0.0:
        return None
    cfg = ApproachCfg(stand_off_m=float(args_cli.standoff))
    lookahead = float(robot_profile().lookahead_m)
    leg = round(cfg.goal_slowdown_m + lookahead, 9)
    return replace(cfg, lookahead_m=lookahead, leg_m=leg, leg_min_m=lookahead, leg_max_m=max(cfg.leg_max_m, leg))


def log_approach(plan: PlanResult) -> None:
    """Say where the route's final approach stops, or that no stop passed its rules."""
    a = plan.approach
    if a is None:
        within = args_cli.max_goal_snap - approach_settings().goal_snap_margin_m
        log(
            f"approach: no stop {args_cli.standoff:g} m or more from the person's footprint and within {within:g} m "
            "of their centre passes the rules (the ground at the stop and along the leg, a free leg the robot can "
            "reach, the turn onto it): the route ends at the free cell nearest them, as with --standoff 0"
        )
        return
    log(
        f"approach: stops {a.stand_off_m:.2f} m from the person's footprint at {a.bearing_deg:.0f} deg from their "
        f"centre (side cost {a.side_cost:.2f}), facing them at the end of a {a.leg_m:.1f} m straight leg; flaws: "
        + (", ".join(a.flaws) or "none")
    )


def new_route_planner(ctx: dict) -> PlanFn | None:
    """How a robot that maps on its own (``--replan``) plans a new route: the way the first route was planned. With a
    final approach, :func:`plan_approach` on the robot's own map to the same footprint, face and settings, from where
    the robot is (with the start and goal snapping of every new plan); without one (``--standoff 0``, a goal that is
    no person) None, A* to the goal."""
    cfg: ApproachCfg | None = ctx["approach_cfg"]
    if cfg is None:
        return None
    snapping = onboard_cfg().replanning
    goal, face_xy = ctx["goal_footprint"], ctx["goal_pin"].face_xy

    def plan_fn(tmap: TraversabilityMap, start_xy: np.ndarray) -> PlanResult:
        return plan_approach(
            tmap,
            start_xy,
            goal,
            face_xy=face_xy,
            cfg=cfg,
            max_goal_snap_m=snapping.max_goal_snap_m,
            max_start_snap_m=snapping.max_start_snap_m,
        )

    return plan_fn


def traversability_cfg(profile: RobotProfile) -> TraversabilityCfg:
    """The robot's planner limits with the command-line overrides."""
    a = args_cli
    overrides = {
        "max_slope_deg": a.max_slope,
        "max_climb_deg": a.max_climb,
        "max_step_m": a.max_step,
        "max_roughness_m": a.max_roughness,
        "robot_radius_m": a.robot_radius,
        "w_cross_slope": a.cross_slope_weight,
    }
    return replace(profile.traversability, **{k: v for k, v in overrides.items() if v is not None})


def load_map_and_pins() -> dict:
    """The elevation map, the obstacles of the surface map, the pins and the robot's start, as the command line
    asks for them. Returns a dict with what a plan (one person, or a tour) is built from."""
    a = args_cli
    if (a.report or a.elevation) and a.ground_truth:
        sys.exit("[rescue] --ground_truth plans on the ground truth: drop --report / --elevation (or the flag)")
    if a.report or a.elevation:
        z, grid, source = load_elevation(a.report or a.elevation, a.grid, layer=a.gcs_layer)
        mode = "drone_map"
    else:
        t0 = time.time()
        z, grid, source = ground_truth_elevation(a.resolution)
        mode = "ground_truth"
        log(f"ground truth rasterised in {time.time() - t0:.1f} s")
    known = 100 * np.mean(np.isfinite(z))
    log(f"map: {source}, {grid.nx} x {grid.ny} cells of {grid.resolution} m, {known:.1f} % known")

    # what stands on the terrain, pinned or not: the camera's surface map of a drone_gcs report
    surface = None
    if a.report and a.no_surface_obstacles:
        log("--no_surface_obstacles: obstacles come from the pins only")
    elif a.report:
        surface = load_surface(a.report, grid)
        if surface is None:
            log("the report has no surface map (maps/surface_max.npy): obstacles come from the pins only")

    # the dressed site: what the simulator spawns, the robot's start and the truth to check the drone's pins against
    site_pins: list[Pin] = []
    site_objects: list[dict] = []
    home = None
    if not a.plain_terrain:
        gt = site_ground_truth(a.sar_seed)
        site_objects = list(gt["objects"])
        site_pins = pins_from_data(gt["objects"], source=f"SAR site seed {a.sar_seed}")
        home = np.array([gt["home"]["x"], gt["home"]["y"]], dtype=float)
        counts = {k: v for k, v in gt["counts"].items() if v}
        log(f"SAR site seed {a.sar_seed}: {counts}, landing pad at {home.tolist()}")

    # pins: an explicit file, else the report's detections, else the site's ground truth
    pins_path = Path(a.pins).expanduser() if a.pins else (report_pins_file(a.report) if a.report else None)
    drone_pins = pins_path is not None
    if drone_pins:
        pins = load_pins(pins_path, confirmed_only=not a.all_pins)
        pins_source = str(pins_path)
    else:
        if a.report:
            log("the report has no detections.json / pins.json: using the site's ground truth for the pins")
        pins, pins_source = list(site_pins), (f"SAR site seed {a.sar_seed} ground truth" if site_pins else "none")
    log(f"pins: {len(pins)} from {pins_source} ({', '.join(sorted({p.label for p in pins})) or 'none'})")

    # start: --start, else the landing pad (site, else a pin), else the default spot on the border
    pad = next((p for p in pins if p.label == "landing_pad"), None)
    if a.start is not None:
        start = np.array(a.start, dtype=float)
    elif home is not None:
        start = home.copy()  # the ground robot deploys from the drone's base
    else:
        start = pad.xy.copy() if pad is not None else np.array(DEFAULT_START, dtype=float)
    requested_start = start.copy()
    apron_cells = 0
    if mode == "drone_map" and not a.no_apron:
        # the base sits on the flat border around the surveyed terrain, which a survey map leaves out (drone_lab) or
        # knows only where the drone happened to scan it (drone_gcs)
        old_grid, old_extent, start_was_on_map = grid, grid.extent, on_map(grid, start)
        z, grid, apron = extend_with_apron(z, grid, *survey_site_bounds())
        if surface is not None:
            surface = carry_to_grid(surface, old_grid, grid, np.nan)  # the map's cells keep their place in the world
        apron_cells = int(apron.sum())
        if apron_cells:
            log(
                f"added the site's flat apron around the surveyed terrain: {apron_cells} cells at z = 0 the drone "
                f"did not map (its own cells are unchanged) -> {grid.nx} x {grid.ny} cells, {grid.extent}"
                + ("" if start_was_on_map else f"; the start {start.round(2).tolist()} was off the map {old_extent}")
            )
    if not on_map(grid, start):
        start = np.clip(start, [grid.x_min + 0.5, grid.y_min + 0.5], [grid.x_max - 0.5, grid.y_max - 0.5])
        log(
            f"WARNING: the start {requested_start.round(2).tolist()} is outside the map {grid.extent}: moved "
            f"{np.linalg.norm(start - requested_start):.1f} m onto the map edge, to {start.round(2).tolist()}"
        )

    # The surface map against the terrain map, once the apron has its height: the camera sees more of the border
    # than the mapping rays reach, and what stands there (a tree next to the landing pad) is an obstacle too.
    obstacles = None if surface is None else surface_obstacles(z, surface, a.obstacle_height)

    if drone_pins:
        # the detector does not tell lying from standing; the height of its pin above the ground does
        pins = infer_person_poses(pins, z, grid)
        poses = [p.pose for p in pins if p.label == "person"]
        if poses:
            log(
                f"people from the pins' height above the ground: {poses.count('lying')} lying, "
                f"{poses.count('standing')} standing" + (f", {poses.count('')} unknown" if "" in poses else "")
            )

    map_label = "terrain ground truth" if mode == "ground_truth" else "drone elevation map"
    src_label = f"{map_label} ({grid.resolution:g} m cells)"
    if apron_cells:
        src_label += " + the site's flat apron around it"
    if not a.plain_terrain:
        src_label += f", SAR site seed {a.sar_seed}"
    return {
        "z": z,
        "grid": grid,
        "mode": mode,
        "source": source,
        "src_label": src_label,
        "obstacles": obstacles,
        "apron_cells": apron_cells,
        "site_pins": site_pins,
        "site_objects": site_objects,
        "pins": pins,
        "pins_source": pins_source,
        "drone_pins": drone_pins,
        "start": start,
        "requested_start": requested_start,
    }


def surface_obstacle_counts(tmap: TraversabilityMap) -> tuple[int, int]:
    """Cells the surface map marks as obstacles, and how many of them were open ground without it: closed neither
    by the terrain limits (a wall is in the surface map too) nor by a pin's footprint."""
    marked = tmap.lethal_obstacles
    added = marked & ~tmap.lethal_terrain & ~tmap.lethal_objects
    return int(marked.sum()), int(added.sum())


def log_surface_obstacles(tmap: TraversabilityMap) -> None:
    """Say how many cells the report's surface map made no-go areas, and how many of them it alone closed."""
    marked, added = surface_obstacle_counts(tmap)
    log(
        f"surface map: {marked} cells with something standing more than {args_cli.obstacle_height:g} m above the "
        f"terrain map are no-go areas; {added} of them were open ground for the terrain limits and the pins"
    )


def build_plan(run_dir: Path, profile: RobotProfile) -> dict:
    """Map + pins -> traversability -> route. Returns a dict with everything the walk and the figures need."""
    a = args_cli
    site = load_map_and_pins()
    z, grid, mode, source, src_label = site["z"], site["grid"], site["mode"], site["source"], site["src_label"]
    obstacles, apron_cells = site["obstacles"], site["apron_cells"]
    site_pins, pins, pins_source, drone_pins = site["site_pins"], site["pins"], site["pins_source"], site["drone_pins"]
    start, requested_start = site["start"], site["requested_start"]

    # goal: --goal (a person placed there), else a person pin (by id, or the default selection)
    if a.goal is not None:
        goal = Pin(id="goal", label="person", x=float(a.goal[0]), y=float(a.goal[1]), pose=a.person_pose)
        pins = [p for p in pins if not (p.label == "person" and np.linalg.norm(p.xy - goal.xy) < 0.5)] + [goal]
        candidates = [goal]
    elif a.goal_pin is not None:
        chosen = select_goal_pin(pins, pin_id=a.goal_pin)
        if chosen is None:
            sys.exit(f"[rescue] no pin with id {a.goal_pin}")
        candidates = [chosen]
    else:
        candidates = goal_candidates(pins, start)
        if not candidates:
            log("no person pin; using the default goal")
            goal = Pin(id="goal", label="person", x=DEFAULT_GOAL[0], y=DEFAULT_GOAL[1], pose=a.person_pose)
            pins = [*pins, goal]
            candidates = [goal]

    tcfg = traversability_cfg(profile)
    approach_cfg = approach_settings()
    t0 = time.time()
    people = [p for p in pins if p.label == "person"]  # a tour gives all of them a goal's footprint
    for goal_pin in candidates:
        sized = people if a.tour_footprints else [goal_pin]
        footprints = goal_footprints(pins, sized)
        tmap = compute_traversability(z, grid, tcfg, footprints=footprints, obstacles=obstacles)
        # the approach ends next to a person: another goal (--goal_pin with the landing pad, a crate) gets none
        with_approach = approach_cfg is not None and goal_pin.label == "person"
        if not with_approach:
            plan: PlanResult = plan_path(tmap, start, goal_pin.xy, max_goal_snap_m=a.max_goal_snap)
        else:  # a stop next to the person's planning footprint, else the route above as it is
            plan = plan_approach(
                tmap,
                start,
                goal_footprint(footprints, goal_pin),
                face_xy=goal_pin.face_xy,
                cfg=approach_cfg,
                max_goal_snap_m=a.max_goal_snap,
            )
        if plan.success:
            break
        if plan.start_failed:  # the start's problem, not this person's: no other person is reachable either
            log(f"no route from the start {start.round(2).tolist()}: {plan.message}")
            break
        log(f"no route to {goal_pin.label} {goal_pin.id} at {goal_pin.xy.round(2).tolist()}: {plan.message}")
    log(f"traversability ({profile.name} limits) {tmap.summary()}")
    if obstacles is not None:
        log_surface_obstacles(tmap)
    log(
        f"goal: {goal_pin.label} {goal_pin.id} at {goal_pin.xy.round(2).tolist()}"
        f"{f' ({goal_pin.pose})' if goal_pin.pose else ''}, {np.linalg.norm(goal_pin.xy - start):.1f} m from the "
        f"start {start.round(2).tolist()}"
    )
    log(f"plan ({time.time() - t0:.2f} s): {plan.message}")
    if not with_approach:
        approach_cfg = None  # no approach was planned, and a robot that maps on its own plans none either
    elif plan.success:
        log_approach(plan)

    # a drone pin against the truth: which real person it marks, and how far off it is
    goal_check = None
    true_people = [p for p in site_pins if p.label == "person"]
    if drone_pins and true_people and goal_pin.id != "goal":
        nearest = min(true_people, key=lambda p: float(np.linalg.norm(p.xy - goal_pin.xy)))
        err = float(np.linalg.norm(nearest.xy - goal_pin.xy))
        goal_check = {"true_person": nearest.id, "pose": nearest.pose, "pin_error_m": round(err, 3)}
        log(f"check: the pin marks {nearest.id} ({nearest.pose}), {err:.2f} m from that person's true centre")

    from drone_lab.teaming.plots import plot_plan

    plot_plan(
        tmap,
        plan,
        run_dir / "plan.png",
        pins=pins,
        goal_pin=goal_pin,
        source=src_label,
        theme=a.theme,
        full_view=True,
        robot=profile.name,
    )
    plan_json = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "robot": profile.key,
        "map_mode": mode,
        "map_source": source,
        "pins_source": pins_source,
        "grid": grid.to_dict(),
        "apron_cells": apron_cells,
        "surface_obstacle_cells": surface_obstacle_counts(tmap)[0],
        "surface_obstacle_cells_added": surface_obstacle_counts(tmap)[1],
        "start_requested_xy": [float(v) for v in requested_start],
        "start_xy": [float(v) for v in start],
        "person_xy": [float(goal_pin.x), float(goal_pin.y)],
        "person_pose": goal_pin.pose or a.person_pose,
        "sar_seed": None if a.plain_terrain else a.sar_seed,
        "goal_pin": goal_pin.to_dict(),
        "goal_check": goal_check,
        "pins": [p.to_dict() for p in pins],
        "traversability_cfg": tcfg.to_dict(),
        "traversability": tmap.summary(),
        "approach_cfg": None if approach_cfg is None else approach_cfg.to_dict(),
        "plan": plan.to_dict(),
        "path_xy": np.round(plan.path_xy, 4).tolist(),
        "path_z": np.round(plan.path_z, 4).tolist(),
        "raw_xy": np.round(plan.raw_xy, 4).tolist(),
    }
    (run_dir / "plan.json").write_text(json.dumps(plan_json, indent=1))
    save_traversability(run_dir / "traversability.npz", tmap)
    log(f"wrote {run_dir / 'plan.png'} and plan.json")
    return {
        "tmap": tmap,
        "plan": plan,
        "pins": pins,
        "goal_pin": goal_pin,
        "goal_check": goal_check,
        "true_people": true_people,
        "site_objects": site["site_objects"],
        "start": start,
        "mode": mode,
        "source": src_label,
        # what the plan was made from: a robot that maps on its own starts from the same map, and plans its new
        # routes the same way
        "elevation": z,
        "obstacles": obstacles,
        "footprints": footprints,
        "goal_footprint": goal_footprint(footprints, goal_pin) if with_approach else None,
        "traversability_cfg": tcfg,
        "approach_cfg": approach_cfg,
    }


def save_traversability(path: Path, tmap: TraversabilityMap) -> None:
    g = tmap.grid
    np.savez_compressed(
        path,
        elevation=tmap.elevation,
        cost=tmap.cost,
        lethal=tmap.lethal,
        slope_deg=tmap.slope_deg,
        step=tmap.step,
        roughness=tmap.roughness,
        clearance=tmap.clearance,
        grid=np.array([g.x_min, g.y_min, g.resolution, g.nx, g.ny]),
    )


# ------------------------------------------------------------------------------------------------------ tour
def leg_options() -> list[str]:
    """The :data:`LEG_OPTIONS` of this run that differ from their defaults, as command-line words."""
    words = []
    for flag, name in LEG_OPTIONS.items():
        value = getattr(args_cli, name)
        if value == parser.get_default(name):
            continue
        if value is True:  # a switch
            words.append(flag)
        elif flag in LEG_PATH_OPTIONS:
            words += [flag, str(Path(value).expanduser().resolve())]
        else:
            words += [flag, str(value)]
    return words


def leg_commands(run_dir: Path, tour: TourResult, people: list[Pin]) -> list[str]:
    """One command per leg of the tour: this script from the leg's start to its person, with this run's options.
    Every leg stops where the tour does (``--standoff 0``: at the free cell nearest the person, as ``tour.png`` shows
    it, whatever the default). Every command ends with ``"$@"``, so options given to ``tour_legs.sh`` (``--video``,
    ...) reach every leg."""
    commands = []
    for k, (leg, person) in enumerate(zip(tour.legs, people, strict=True), start=1):
        x, y = leg.start_xy
        words = ["python", str(Path(__file__).resolve()), "--start", f"{x:.3f}", f"{y:.3f}"]
        words += ["--goal_pin", str(person.id), "--tour_footprints", "--standoff", "0"]
        words += ["--out", f"{run_dir}_leg{k}", *leg_options()]
        commands.append(shlex.join(words) + ' "$@"')
    return commands


def build_tour(run_dir: Path, profile: RobotProfile) -> int:
    """Map + pins -> traversability -> one route past the nearest reachable people, in the cheapest order.

    Writes ``tour.json``, ``tour.png`` and ``tour_legs.sh``. Returns the exit code (2: no route).
    """
    a = args_cli
    if a.goal is not None or a.goal_pin is not None:
        sys.exit("[rescue] --tour visits the person pins: drop --goal / --goal_pin (or the flag)")
    if a.tour < 0:
        sys.exit("[rescue] --tour N: N is a number of people (0 or no N: all of them)")
    if a.standoff > 0.0:
        sys.exit("[rescue] a tour stops at the free cell nearest each person: drop --standoff (or --tour)")
    site = load_map_and_pins()
    grid, pins, start = site["grid"], site["pins"], site["start"]
    people = sorted((p for p in pins if p.label == "person"), key=lambda p: float(np.linalg.norm(p.xy - start)))
    if not people:
        log("no person pin: nobody to visit")
        return 2

    # every person is a goal here, so every person gets the footprint the single-goal plan gives its goal
    tcfg = traversability_cfg(profile)
    t0 = time.time()
    tmap = compute_traversability(
        site["z"], grid, tcfg, footprints=goal_footprints(pins, people), obstacles=site["obstacles"]
    )
    log(f"traversability ({profile.name} limits) {tmap.summary()}")
    if site["obstacles"] is not None:
        log_surface_obstacles(tmap)

    # the nearest people the robot can get to (nearest first), then the cheapest order to visit them in
    reachable, unreachable = [], []
    for person in people:
        alone = plan_path(tmap, start, person.xy, max_goal_snap_m=a.max_goal_snap, smooth=False)
        if alone.start_failed:  # the start's problem: nobody is reachable
            log(f"no route from the start {start.round(2).tolist()}: {alone.message}")
            return 2
        if alone.success:
            reachable.append(person)
        else:
            unreachable.append(person)
            log(f"no route to {person.label} {person.id} at {person.xy.round(2).tolist()}: {alone.message}")
    if not reachable:
        log("no route: none of the people can be reached")
        return 2
    chosen = reachable[: a.tour] if a.tour else reachable
    tour = plan_tour(tmap, start, [p.xy for p in chosen], max_goal_snap_m=a.max_goal_snap)
    if not tour.success:
        log(f"no tour: {tour.message}")
        return 2
    visited = [chosen[i] for i in tour.order]
    stranded = [chosen[i] for i in tour.stranded]
    for person in stranded:
        log(
            f"left out {person.label} {person.id} at {person.xy.round(2).tolist()}: no visiting order takes them in "
            "with the others (the robot could not walk back out of where one of them has it stop)"
        )
    speed = profile.cruise_speed
    log(
        f"tour ({time.time() - t0:.2f} s): {len(visited)} of {len(people)} people ({len(unreachable)} not reachable"
        + (f", {len(stranded)} left out" if stranded else "")
        + "), "
        f"order {tour.method}: {tour.length_m:.1f} m, cost {tour.cost:.1f}, about {tour.length_m / speed:.0f} s of "
        f"walking at {speed:g} m/s"
    )
    print(" leg  person        from x, y [m]      stop x, y [m]     length [m]     cost   time [s]", flush=True)
    legs_json = []
    for k, (leg, person) in enumerate(zip(tour.legs, visited, strict=True), start=1):
        (x0, y0), (x1, y1) = leg.start_snapped_xy, leg.goal_snapped_xy
        print(
            f" {k:3d}  {person.id!s:<12} {x0:8.2f}, {y0:7.2f}   {x1:8.2f}, {y1:7.2f}   {leg.length_m:10.1f} "
            f"{leg.graph_cost:8.1f} {leg.length_m / speed:10.0f}",
            flush=True,
        )
        legs_json.append(
            {
                "leg": k,
                "pin": person.to_dict(),
                "from_xy": [round(float(x0), 4), round(float(y0), 4)],
                "stop_xy": [round(float(x1), 4), round(float(y1), 4)],
                "stop_to_person_m": round(leg.goal_snap_m, 3),
                "length_m": round(leg.length_m, 3),
                "cost": round(leg.graph_cost, 3),
                "walk_time_s": round(leg.length_m / speed, 1),
                "path_xy": np.round(leg.path_xy, 4).tolist(),
                "path_z": np.round(leg.path_z, 4).tolist(),
            }
        )

    from drone_lab.teaming.plots import plot_tour

    src_label = site["src_label"]
    if unreachable:
        src_label += f"  |  {len(unreachable)} of the {len(people)} people not reachable"
    if stranded:
        src_label += f"  |  {len(stranded)} left out (no way back up)"
    plot_tour(tmap, tour, run_dir / "tour.png", pins=pins, source=src_label, theme=a.theme, robot=profile.name)
    tour_json = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "robot": profile.key,
        "map_mode": site["mode"],
        "map_source": site["source"],
        "pins_source": site["pins_source"],
        "grid": grid.to_dict(),
        "apron_cells": site["apron_cells"],
        "surface_obstacle_cells": surface_obstacle_counts(tmap)[0],
        "surface_obstacle_cells_added": surface_obstacle_counts(tmap)[1],
        "start_requested_xy": [float(v) for v in site["requested_start"]],
        "start_xy": [float(v) for v in start],
        "sar_seed": None if a.plain_terrain else a.sar_seed,
        "people": len(people),
        "max_people": a.tour or None,
        "order": [p.id for p in visited],
        "unreachable": [p.id for p in unreachable],
        "stranded": [p.id for p in stranded],
        "method": tour.method,
        "length_m": round(tour.length_m, 3),
        "cost": round(tour.cost, 3),
        "cruise_speed_mps": speed,
        "walk_time_s": round(tour.length_m / speed, 1),
        "legs": legs_json,
        "pins": [p.to_dict() for p in pins],
        "traversability_cfg": tcfg.to_dict(),
        "traversability": tmap.summary(),
    }
    (run_dir / "tour.json").write_text(json.dumps(tour_json, indent=1))
    lines = [
        "#!/usr/bin/env bash",
        f"# The legs of the tour in {run_dir}, to walk one after another in the simulator.",
        "# Each command plans its own leg again, from the tour's stop to the next person, with the tour's footprints",
        "# (--tour_footprints) and its stops (--standoff 0), so it finds the leg of tour.png. Options given to this",
        "# script go to every leg, e.g.: bash tour_legs.sh --video",
        *leg_commands(run_dir, tour, visited),
    ]
    (run_dir / "tour_legs.sh").write_text("\n".join(lines) + "\n")
    log(f"wrote {run_dir / 'tour.png'}, tour.json and tour_legs.sh")
    return 0


# ------------------------------------------------------------------------------------------------------ walk
def configure_env(env_cfg, ctx: dict, profile: RobotProfile, max_time: float) -> None:
    """Route, site or person, follower settings, episode length and video camera."""
    from drone_lab.tasks.rescue.rescue_env_cfg import add_sar_site, person_asset_cfg, use_plain_terrain

    plan: PlanResult = ctx["plan"]
    tmap = ctx["tmap"]
    goal = ctx["goal_pin"]
    cmd = env_cfg.commands.base_velocity
    cmd.path_xy = np.round(plan.path_xy, 4).tolist()
    cmd.path_z = None  # heights come from the simulated terrain itself (exact), not from the planning map
    # the straight leg the route ends in, as planned: the robot stops at the line across its end, facing the person
    cmd.final_leg_m = 0.0 if plan.approach is None else float(plan.approach.leg_m)
    cmd.person_xy = (float(goal.x), float(goal.y))
    cmd.cruise_speed = float(profile.cruise_speed)
    cmd.lookahead_m = float(profile.lookahead_m)
    cmd.respawn_on_fall = args_cli.retries > 0
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.num_envs > 1:
        env_cfg.events.reset_base.params.update({"xy_jitter": 0.15, "yaw_jitter": 0.15})
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = max_time + 30.0
    # the task ends a robot's episode a while after it arrives (a time-out that resets it onto the start of the
    # route): that must come after the hold, or the respawn would be logged as where the robot stopped
    goal_done = getattr(env_cfg.terminations, "goal_reached", None)
    if goal_done is not None:
        goal_done.params["hold_s"] = max(float(goal_done.params.get("hold_s", 0.0)), args_cli.hold + 1.0)
    if args_cli.plain_terrain:
        # one person on the terrain under the pin, across the final approach (the robot walks up to their side)
        end_dir = plan.path_xy[-1] - plan.path_xy[max(0, len(plan.path_xy) - 6)] if len(plan.path_xy) > 1 else [1, 0]
        yaw = math.atan2(end_dir[1], end_dir[0])
        pz = float(np.nan_to_num(tmap.height_at(np.array([[goal.x, goal.y]]))[0], nan=0.0))
        lying = (goal.pose or args_cli.person_pose).startswith("lying")
        use_plain_terrain(env_cfg, person_asset_cfg((goal.x, goal.y), pz, lying=lying, yaw=yaw))
    elif getattr(env_cfg.scene, "sar_site", None) is not None:
        env_cfg.scene.sar_site.spawn.seed = args_cli.sar_seed
    else:
        add_sar_site(env_cfg, args_cli.sar_seed)
    if args_cli.replan or matches_objects(ctx):
        from drone_lab.tasks.rescue.rescue_env_cfg import add_mapping_sensor

        # the terrain and every object the simulator spawns (no object on the plain terrain)
        add_mapping_sensor(env_cfg, ctx["site_objects"])
    if args_cli.record_video:
        from isaaclab_visualizers.kit import KitVisualizerCfg

        open_window = "kit" in (args_cli.visualizer or [])
        w, h = args_cli.video_size
        eye, lookat = overview_camera(plan)
        env_cfg.sim.visualizer_cfgs = [
            KitVisualizerCfg(
                headless=not open_window,
                window_width=w,
                window_height=h,
                eye=eye,
                lookat=lookat,
                background_color=None,  # the sky dome behind the terrain, not a flat colour
            )
        ]
        args_cli.enable_cameras = True
        if not open_window:
            args_cli.headless = True


def add_ground_to_horizon(stage, term, terrain_generator) -> None:
    """Grass from the site's edge to the horizon, for the video camera only (as in the drone mission's video).

    The robot starts on the landing pad near a corner of the site, so the follow camera's first shots look past the
    terrain edge, where the renderer would otherwise show an empty background.
    """
    from drone_lab.sar.chase_view import isolate_chase_view, rim_points, spawn_ground_skirt
    from drone_lab.tasks.rescue.rescue_env_cfg import SITE_PRIM_PATH
    from drone_lab.teaming.inputs import survey_site_bounds

    bounds = survey_site_bounds(terrain_generator)[1]
    rim_z = float(np.min(term.terrain_height(rim_points(bounds))))
    isolate_chase_view(stage, VIEWER_CAMERA, [])
    spawn_ground_skirt(stage, bounds, rim_z - 0.005, f"{SITE_PRIM_PATH}/Looks/ground_grass")


def overview_camera(plan: PlanResult) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """High oblique camera (eye, lookat) that frames the whole route."""
    p = plan.path_xy
    lo, hi = p.min(axis=0), p.max(axis=0)
    c = 0.5 * (lo + hi)
    size = max(float(np.max(hi - lo)), 6.0)
    zc = float(np.mean(plan.path_z)) if len(plan.path_z) else 0.0
    eye = (float(c[0] - 0.35 * size), float(c[1] - 0.95 * size), zc + 0.75 * size)
    return eye, (float(c[0]), float(c[1]), zc)


def load_policy(checkpoint: str, env, device: str, task: str):
    """Return ``(policy, kind)``; ``policy(obs) -> actions`` for the policy observation group."""
    import torch

    if not checkpoint:
        raise SystemExit(f"{task} has no default policy: pass --checkpoint (an RSL-RL model_*.pt or a policy.pt)")
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        policy = torch.jit.load(str(path), map_location=device)
        policy.eval()
        return policy, "torchscript"
    except Exception:  # not a TorchScript archive -> RSL-RL training checkpoint
        pass
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )

    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    agent_cfg.device = device
    runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions), agent_cfg)
    runner.load(str(path), map_location=device)
    runner.alg.eval_mode()
    policy = runner.alg.get_policy().as_jit().to(device)
    policy.eval()
    return policy, "rsl_rl"


def termination_causes(base, env_id: int) -> list[str]:
    """Names of the termination terms that ended ``env_id``'s last episode (e.g. ``base_contact``, ``flipped``)."""
    tm = base.termination_manager
    names = list(tm.active_terms)
    flags = getattr(tm, "_last_episode_dones", None)  # kept across the reset that follows the termination
    try:
        row = flags[env_id].tolist() if flags is not None else [bool(tm.get_term(n)[env_id]) for n in names]
    except Exception:
        return []
    return [n for n, v in zip(names, row, strict=False) if v]


class FollowCam:
    """Smoothed 3/4-rear chase camera for a Kit visualizer (world-frame eye/target set before every capture).

    Over the last :attr:`arrival_m` metres it swings round to look across the line from the robot to the person, so
    the two end up next to each other in the picture instead of one behind the other.
    """

    arrival_m = 3.5
    """Distance to the goal at which the arrival view starts [m]."""
    arrival_aim = 0.4
    """Where the arrival view aims on the line from the robot (0) to the person (1). Nearer the robot, which the
    camera is still close to while it swings round, so the robot stays clear of the frame's edge."""

    def __init__(self, viz, scale: float = 1.0):
        self.viz = viz
        self.back, self.side, self.up, self.ahead = 2.6 * scale, 1.1 * scale, 1.5 * scale, 1.4 * scale
        self.arrival_dist, self.arrival_up = 3.8 * scale, 1.9 * scale
        self.pos: np.ndarray | None = None
        self.yaw = 0.0
        self.blend = 0.0
        self.arrival_side = 0.0
        # the video renders VIEWER_CAMERA: set it directly as well (the visualizer moves its viewport's active camera)
        try:
            from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view
        except ImportError as exc:
            log(f"WARNING: no direct control of the video camera ({exc}); it follows the visualizer's view")
            set_kit_renderer_camera_view = None
        self.set_renderer_view = set_kit_renderer_camera_view

    def update(self, pos: np.ndarray, yaw: float, person=None, to_go: float | None = None) -> None:
        """Chase the robot; near the goal blend into the arrival view of the robot and the person."""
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
        if person is not None and to_go is not None:
            b = float(np.clip((self.arrival_m - to_go) / (0.6 * self.arrival_m), 0.0, 1.0))
            self.blend = max(self.blend, b * b * (3 - 2 * b))  # smoothstep; never swing back once arriving
            person = np.asarray(person, dtype=float)
            mid = self.pos + self.arrival_aim * (person - self.pos) + np.array([0.0, 0.0, 0.35])
            d = person[:2] - self.pos[:2]
            d = d / max(float(np.linalg.norm(d)), 1e-6)
            across = np.array([-d[1], d[0], 0.0])
            if self.arrival_side == 0.0 and self.blend > 0.0:  # the chase camera's side as the view starts: stay there
                self.arrival_side = 1.0 if float(np.dot(eye - mid, across)) >= 0.0 else -1.0
            view = self.arrival_side * across - 0.35 * np.array([d[0], d[1], 0.0])
            view /= float(np.linalg.norm(view))
            arrival_eye = mid + self.arrival_dist * view + np.array([0.0, 0.0, self.arrival_up])
            eye = (1 - self.blend) * eye + self.blend * arrival_eye
            target = (1 - self.blend) * target + self.blend * mid
        self.apply(eye, target)

    def apply(self, eye, target) -> None:
        eye = tuple(float(v) for v in eye)
        target = tuple(float(v) for v in target)
        self.viz.set_camera_view(eye, target)
        if self.set_renderer_view is not None:  # logs a warning itself when the viewport cannot be moved
            self.set_renderer_view(eye=np.array(eye), target=np.array(target), camera_prim_path=VIEWER_CAMERA)


class Overlay:
    """HUD text (top left) and a minimap with the robot's trail (top right), drawn onto the video frames (PIL).

    Both sit along the top edge, over the far part of the view: the follow camera keeps the robot, the ground ahead
    of it and, on arrival, the person in the lower and middle parts of the frame.
    """

    def __init__(self, ctx: dict, robot_name: str, size_px: int = 240, theme: str = "light"):
        from matplotlib import font_manager
        from PIL import ImageFont

        from drone_lab.teaming.plots import render_minimap

        self.mini, self.to_px = render_minimap(
            ctx["tmap"], ctx["plan"], pins=ctx["pins"], goal_pin=ctx["goal_pin"], size_px=size_px, theme=theme
        )
        drone_map = ctx["mode"] == "drone_map"
        goal = "walks the drone's route" if drone_map else "walks to the person"
        self.title = f"Rescue finale: {robot_name} {goal}"
        self.caption = "drone map + route" if drone_map else "terrain ground truth + route"
        font_path = font_manager.findfont("DejaVu Sans")
        bold_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        self.font = ImageFont.truetype(font_path, 19)
        self.font_small = ImageFont.truetype(font_path, 17)
        self.font_bold = ImageFont.truetype(bold_path, 21)
        self.trail: list[tuple[float, float]] = []
        self.mini_xy: tuple[int, int] | None = None

    def draw(
        self, frame: np.ndarray, *, t: float, to_go: float, speed: float, falls: int, status: str, robot_xy
    ) -> np.ndarray:
        from PIL import Image, ImageDraw

        img = Image.fromarray(frame).convert("RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        # HUD (top left)
        line = f"t {t:5.1f} s    to go {to_go:4.1f} m    speed {speed:4.2f} m/s    falls {falls}"
        w = 28 + max(d.textlength(self.title, font=self.font_bold), d.textlength(line, font=self.font))
        hud_right = 14 + w
        d.rounded_rectangle((14, 12, hud_right, 12 + 74), radius=10, fill=(16, 16, 15, 160))
        d.text((28, 18), self.title, font=self.font_bold, fill=(240, 239, 236, 255))
        d.text((28, 50), line, font=self.font, fill=(225, 224, 217, 255))
        if status:
            ok = status.startswith("Reached")
            color = (12, 163, 12, 230) if ok else (208, 59, 59, 230)
            text = ("✓ " if ok else "✗ ") + status
            wb = 28 + d.textlength(text, font=self.font_bold)
            d.rounded_rectangle((14, 94, 14 + wb, 94 + 40), radius=10, fill=color)
            d.text((28, 100), text, font=self.font_bold, fill=(255, 255, 255, 255))
        img = Image.alpha_composite(img, layer)
        # minimap (top right) with the trail and the robot, its caption right-aligned underneath
        mini = Image.fromarray(self.mini.copy())
        md = ImageDraw.Draw(mini)
        if robot_xy is not None:
            self.trail.append((float(robot_xy[0]), float(robot_xy[1])))
        if len(self.trail) > 1:
            cols, rows = self.to_px(np.array([p[0] for p in self.trail]), np.array([p[1] for p in self.trail]))
            md.line(list(zip(cols.tolist(), rows.tolist(), strict=False)), fill=(42, 120, 214), width=3)
        if robot_xy is not None:
            c, r = self.to_px(np.array([robot_xy[0]]), np.array([robot_xy[1]]))
            c, r = float(c[0]), float(r[0])
            md.ellipse((c - 7, r - 7, c + 7, r + 7), fill=(42, 120, 214), outline=(252, 252, 251), width=2)
        m = mini.size[0]
        if self.mini_xy is None:  # beside the HUD, or below it and the status badge in a narrow video
            x0 = img.size[0] - m - 20
            self.mini_xy = (x0, 12 if x0 >= hud_right + 16 else 144)
        x0, y0 = self.mini_xy
        border = Image.new("RGBA", (m + 6, m + 6), (252, 252, 251, 255))
        img.paste(border, (x0, y0))
        img.paste(mini.convert("RGBA"), (x0 + 3, y0 + 3))
        draw = ImageDraw.Draw(img)
        draw.text(
            (x0 + 3 + m - draw.textlength(self.caption, font=self.font_small), y0 + m + 12),
            self.caption,
            font=self.font_small,
            fill=(240, 239, 236, 255),
            stroke_width=2,
            stroke_fill=(16, 16, 15, 255),
        )
        return np.asarray(img.convert("RGB"))


SHARE_CRF = 26
"""x264 quality of the sharing copy (``rescue_share.mp4``): about 5x smaller than the master (imageio quality 7, which
the textured ground pushes to ~10 Mbit/s), same size and frame rate."""


def write_share_copy(master: Path, dst: Path, crf: int = SHARE_CRF, timeout_s: float = 300.0) -> Path | None:
    """Re-encode the video into a smaller H.264 copy for sharing (README, chat); None if ffmpeg is missing or fails."""
    import shutil
    import subprocess

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        log("WARNING: no ffmpeg; no sharing copy of the video")
        return None
    cmd = [
        exe, "-nostdin", "-v", "error", "-y", "-i", str(master), "-c:v", "libx264", "-preset", "medium",
        "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
    ]  # fmt: skip
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        log(f"WARNING: sharing copy failed ({exc})")
        return None
    if r.returncode != 0 or not Path(dst).is_file():
        log(f"WARNING: sharing copy failed (ffmpeg exit {r.returncode}: {r.stderr.strip()[-300:]})")
        return None
    return Path(dst)


def card_frames(png: Path, size: tuple[int, int], seconds: float, fps: int) -> list[np.ndarray]:
    """A figure, letterboxed to the video size, repeated for ``seconds``."""
    from PIL import Image

    width, height = size
    im = Image.open(png).convert("RGB")
    scale = min(width / im.width, height / im.height)
    im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), (252, 252, 251))
    canvas.paste(im, ((width - im.width) // 2, (height - im.height) // 2))
    frame = np.asarray(canvas)
    return [frame] * max(1, int(round(seconds * fps)))


def nearest_person(people: list[Pin], xy: np.ndarray) -> Pin | None:
    """The person of ``people`` nearest to ``xy`` (None without people)."""
    if not people:
        return None
    return min(people, key=lambda q: float(np.linalg.norm(q.xy - xy)))


def sent_to(real_people: list[Pin], goal: Pin) -> Pin | None:
    """The real person of ``real_people`` the robots were sent to: the one nearest to the goal (a drone pin is off
    the person's true centre). A robot's stop is measured against them, even where another person stands nearer to
    it (None without people)."""
    return nearest_person(real_people, goal.xy)


def nearest_true_person(true_people: list[Pin], xy: np.ndarray) -> tuple[str, float] | None:
    """Id of the real person nearest to ``xy`` and the distance to their centre [m] (None without a site)."""
    p = nearest_person(true_people, xy)
    return None if p is None else (p.id, float(np.linalg.norm(p.xy - xy)))


def person_outline(person: Pin) -> np.ndarray | None:
    """The outline ``(K, 2)`` [m] a robot's stop is measured against: the real person's exact footprint; on
    ``--plain_terrain``, where the simulator puts a person at the goal, the goal's pose-sized circle of
    :data:`PERSON_RADIUS` (a corner every 5 deg); None for a person without an outline."""
    if args_cli.plain_terrain:
        pose = "lying" if (person.pose or args_cli.person_pose).startswith("lying") else "standing"
        a = np.radians(np.arange(0.0, 360.0, 5.0))
        return person.xy + PERSON_RADIUS[pose] * np.column_stack([np.cos(a), np.sin(a)])
    return None if person.polygon is None else np.asarray(person.polygon, dtype=float).reshape(-1, 2)


def stop_metrics(
    rows: Sequence[tuple], tmap: TraversabilityMap, arrival_t: float, hold_end_t: float, person: Pin | None
) -> dict:
    """How one robot stopped next to the person (``outcome.approach_walk_metrics``), from its rows of ``walk.csv``
    (time, position, heading, planar speed, commanded yaw rate) and the planning map's slope under it, against the
    outline (:func:`person_outline`) and the centre of ``person`` (None: no real person, so none of the distances).
    ``arrival_t`` / ``hold_end_t``: when the robot arrived and when its hold ended [s] (NaN: it did not)."""
    xy = np.array([(r[2], r[3]) for r in rows], dtype=float).reshape(-1, 2)
    slope = np.full(len(xy), np.nan)  # unknown where the position is
    known = np.isfinite(xy).all(axis=1)
    slope[known] = tmap.sample(tmap.slope_deg, xy[known])
    return approach_walk_metrics(
        [r[0] for r in rows],
        xy,
        [r[5] for r in rows],
        [math.hypot(r[6], r[7]) for r in rows],
        [r[11] for r in rows],
        slope,
        arrival_t,
        hold_end_t,
        None if person is None else person_outline(person),
        np.full(2, np.nan) if person is None else person.xy,
    )


# ------------------------------------------------------------------------------------------ own sensing
def start_sensing(ctx: dict, base, term, robot):
    """The robots' own sensing for the walk (``--replan`` / ``--localize``): the onboard state of every robot, the
    range sensor (with ``--replan``, or for the object match of ``--localize map``), the height scanner (with
    ``--localize map``); with a pose estimate, the path followers steer by it from the first step on. A robot plans
    its new routes the way the first one was planned (:func:`new_route_planner`), and none once it is on the planned
    route's final leg.

    Returns:
        ``(OnboardSensing, range sensor or None, height scanner or None)``.
    """
    from drone_lab.tasks.rescue.rescue_env_cfg import MAPPING_SENSOR
    from drone_lab.teaming.onboard import OnboardSensing

    plan: PlanResult = ctx["plan"]
    sensing = OnboardSensing(
        onboard_cfg(),
        grid=ctx["tmap"].grid,
        elevation=ctx["elevation"],
        traversability_cfg=ctx["traversability_cfg"],
        footprints=ctx["footprints"],
        obstacles=ctx["obstacles"],
        route_xy=plan.path_xy,
        goal_xy=ctx["goal_pin"].xy,
        num_robots=base.num_envs,
        step_dt=base.step_dt,
        final_leg_m=0.0 if plan.approach is None else plan.approach.leg_m,
        plan_fn=new_route_planner(ctx),
    )
    mapper = base.scene[MAPPING_SENSOR] if args_cli.replan or sensing.matching_objects else None
    scanner = base.scene["height_scanner"] if args_cli.localize == "map" else None
    if sensing.localizing:

        def follower_pose(xy: np.ndarray, yaw: np.ndarray, restarted: np.ndarray):
            # called by the command term every step, after the physics: the velocities of that same moment
            velocity = robot.data.root_lin_vel_w.torch[:, :2].detach().cpu().numpy()
            yaw_rate = robot.data.root_ang_vel_w.torch[:, 2].detach().cpu().numpy()
            return sensing.follower_pose(xy, yaw, restarted, velocity, yaw_rate)

        term.pose_source = follower_pose
    c = sensing.cfg
    parts = []
    if c.replan:
        targets = len(mapper.cfg.mesh_prim_paths)
        parts.append(
            f"range sensor of {mapper.num_rays} rays against {targets} meshes (the terrain and {targets - 1} objects), "
            f"mapped every {c.map_period_s:g} s within {c.map.max_range_m:g} m, obstacles above "
            f"{c.map.obstacle_height_m:g} m, a new route when the next {c.replanning.horizon_m:g} m are blocked"
            + (", ending in an approach to the person" if ctx["approach_cfg"] is not None else "")
        )
    if c.localize:
        how = " alone"
        if c.localize == "map":
            how = f", matched against the drone's map every {c.scan_period_s:g} s"
            if sensing.matching_objects:
                how += (
                    f" (the height scan, and the hits of a range sensor of {mapper.num_rays} rays on what stands more "
                    f"than {c.localizer.objects.min_height_m:g} m above the ground against the surface map's "
                    f"{int(ctx['obstacles'].sum())} obstacle cells)"
                )
        parts.append(f"pose from odometry (drift x{args_cli.odometry_drift:g})" + how)
    log("own sensing: " + "; ".join(parts))
    return sensing, mapper, scanner


def log_first_scan(sensing, hits: np.ndarray) -> None:
    """What robot 0's range sensor saw first (a check that the sensor sees the ground and the objects)."""
    r = sensing.robots[0]
    hit = np.all(np.isfinite(hits[0]), axis=1)
    log(
        f"first scan of robot 0: {int(hit.sum())} of {hit.size} rays hit within the sensor's range; its map: "
        f"{int(r.map.seen.sum())} cells seen, {int(r.map.robot_obstacles().sum())} with something standing on them"
    )


def feed_sensing(sensing, step: int, t: float, pos, yaw, term, mapper, scanner, finished) -> list[int]:
    """Hand this step's sensor data to the robots' onboard sensing and give the new routes to the command term.
    Returns the envs that got a new route."""
    hits = scan = None
    mapping, matching = sensing.due_map(step), sensing.due_objects(step)
    if mapper is not None and (mapping or matching):
        hits = mapper.data.ray_hits_w.torch.detach().cpu().numpy()
    if scanner is not None and sensing.due_scan(step):
        scan = scanner.data.ray_hits_w.torch.detach().cpu().numpy()
    if hits is None and scan is None:
        return []
    new_routes = sensing.observe(
        t,
        pos[:, :2],
        yaw,
        progress=term.progress_s.copy(),
        active=~finished,
        map_hits=hits if mapping else None,
        height_scan=scan,
        object_hits=hits if matching else None,
    )
    for e, route in new_routes.items():
        replanner = sensing.robots[e].replanner
        leg_m = replanner.final_leg_m  # the straight leg the new route ends in (its plan's approach; 0: none)
        term.set_route(e, route, final_leg_m=leg_m)
        event = replanner.events[-1]
        ahead = f" {event.blocked_at_m:.1f} m ahead" if event.blocked_at_m is not None else ""
        log(
            f"robot {e} planned again at t={t:.1f} s at ({event.xy[0]:.1f}, {event.xy[1]:.1f}): route {event.reason}"
            f"{ahead}; new route {event.length_m:.1f} m"
            + (f", ending in a {leg_m:.1f} m leg to a stop next to the person" if leg_m > 0.0 else "")
        )
    if step == 0 and mapping and hits is not None:
        log_first_scan(sensing, hits)
    return list(new_routes)


def sensor_description(mapper, scanner, sensing) -> dict:
    """The robots' own sensors, for the summary."""
    out = {}
    if mapper is not None:
        out["range_sensor"] = {
            "rays": int(mapper.num_rays),
            "targets": len(mapper.cfg.mesh_prim_paths),
            "max_distance_m": float(mapper.cfg.max_distance),
        }
        if sensing.cfg.replan:
            out["range_sensor"]["map_every_steps"] = sensing.map_every
        if sensing.matching_objects:
            out["range_sensor"]["object_match_every_steps"] = sensing.scan_every
    if scanner is not None:
        out["height_scanner"] = {"rays": int(scanner.num_rays), "match_every_steps": sensing.scan_every}
    return out


def plot_robot_sensing(ctx: dict, run_dir: Path, sensing, rows0: list, summary: dict, profile: RobotProfile) -> None:
    """``sensing.png``: robot 0's own map at the end, its new routes, where it walked (and thought it walked)."""
    from drone_lab.teaming.plots import plot_sensing

    r = sensing.robots[0]
    walked = np.array([[row[2], row[3]] for row in rows0]).reshape(-1, 2)
    estimated = errors = None
    if sensing.localizing:
        estimated = np.array([[row[18], row[19]] for row in rows0]).reshape(-1, 2)
        last = rows0[-1][0] if rows0 else 0.0
        errors = np.array([e for e in r.errors if e[0] <= last + 1e-9]).reshape(-1, 3)
    found = r.map.found_cells(sensing.open_cells) if r.map is not None else None
    bits = []
    if r.replanner is not None:
        bits.append(f"{r.replanner.replans} new route(s), {int(found.sum())} cells found blocked")
    if sensing.localizing:
        loc = summary.get("localization") or {}
        bits.append(f"pose error {loc.get('error_mean_m')} m on average, {loc.get('error_max_m')} m at most")
    plot_sensing(
        sensing.traversability(0) or ctx["tmap"],
        ctx["plan"],
        run_dir / "sensing.png",
        walked_xy=walked,
        routes=r.routes,
        found=found,
        estimated_xy=estimated,
        errors=errors,
        pins=ctx["pins"],
        goal_pin=ctx["goal_pin"],
        title=f"{profile.name}, robot 0: " + "; ".join(bits),
        subtitle=f"{ctx['source']}  |  outcome: {summary.get('outcome')}"
        + ("" if summary.get("strict_success") is None else f", strict success {summary['strict_success']}"),
        theme=args_cli.theme,
    )


def walk(ctx: dict, run_dir: Path, profile: RobotProfile) -> int:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401  (registers the DroneLab gym ids)
    from drone_lab.video import capture_frame, find_kit_visualizer, open_mp4_writer, playback_speedup

    plan: PlanResult = ctx["plan"]
    tmap = ctx["tmap"]
    goal = ctx["goal_pin"]
    max_time = args_cli.max_time or (90.0 + 3.0 * plan.length_m / max(profile.cruise_speed, 0.1))
    hydra_overrides.append(f"physics={profile.physics}")
    env_cfg = parse_env_cfg(profile.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
    configure_env(env_cfg, ctx, profile, max_time)
    physics_settings = {
        "use_newton_actuators": bool(env_cfg.sim.use_newton_actuators),
        "enable_external_forces_every_iteration": getattr(
            env_cfg.sim.physics, "enable_external_forces_every_iteration", None
        ),
    }
    log(
        f"robot {profile.name}: task {profile.task}, physics {type(env_cfg.sim.physics).__name__} ({profile.physics}, "
        f"{physics_settings}), {env_cfg.scene.num_envs} env(s), dt {env_cfg.sim.dt} x {env_cfg.decimation}, "
        f"max time {max_time:.0f} s"
    )

    exit_code = 0
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(profile.task, cfg=env_cfg)
        base = env.unwrapped
        device = base.device
        policy, policy_kind = load_policy(profile.checkpoint, base, device, profile.task)
        log(f"policy: {profile.checkpoint} ({policy_kind})")
        term = base.command_manager.get_term("base_velocity")
        robot = base.scene["robot"]
        n = base.num_envs
        step_dt = base.step_dt
        print(str(term), flush=True)
        sensing = mapper = scanner = None
        if args_cli.replan or args_cli.localize:
            sensing, mapper, scanner = start_sensing(ctx, base, term, robot)
        localizing = sensing is not None and sensing.localizing

        writer = viz = cam = overlay = None
        fps = args_cli.video_fps
        stride = max(1, args_cli.video_stride)
        if args_cli.record_video:
            viz = find_kit_visualizer(base.sim)
            if viz is None:
                log("WARNING: no Kit visualizer is active; no video")
            else:
                try:
                    add_ground_to_horizon(base.sim.stage, term, env_cfg.scene.terrain.terrain_generator)
                except Exception as exc:  # scenery only
                    log(f"WARNING: no ground beyond the site's edge ({exc})")
                writer = open_mp4_writer(run_dir / "rescue.mp4", fps)
                if args_cli.camera == "follow":
                    cam = FollowCam(viz, scale=profile.camera_scale)
                try:
                    overlay = Overlay(ctx, profile.name, theme=args_cli.theme)
                except Exception as exc:  # the overlay is decoration only
                    log(f"WARNING: no HUD overlay ({exc})")
                if not args_cli.no_cards:
                    for fr in card_frames(run_dir / "plan.png", tuple(args_cli.video_size), 3.0, fps):
                        writer.append_data(fr)
                log(f"video: every {stride} steps at {fps} fps = {playback_speedup(fps, step_dt, stride):g}x real time")

        obs, _ = base.reset()
        # the person's ground point (camera framing on arrival)
        person_w = np.array([goal.x, goal.y, float(term.terrain_height(np.array([[goal.x, goal.y]]))[0])])
        max_steps = int(math.ceil(max_time / step_dt))
        rows = []
        falls: list[list[tuple[float, float, float]]] = [[] for _ in range(n)]
        fall_causes: list[list[str]] = [[] for _ in range(n)]
        reached_t = np.full(n, np.nan)
        held = np.zeros(n, dtype=bool)  # stood at the goal for the whole --hold
        held_t = np.full(n, np.nan)  # when that hold ended
        failed = np.array([""] * n, dtype=object)
        finished = np.zeros(n, dtype=bool)
        best_progress = np.zeros(n)
        best_progress_t = np.zeros(n)
        prev_pos = robot.data.root_pos_w.torch.detach().cpu().numpy().copy()
        t_wall = time.time()
        steps_done = 0
        interrupted = None
        status_text = ""
        try:
            with torch.inference_mode():
                for step in range(max_steps):
                    actions = policy(obs["policy"])
                    obs, _, terminated, truncated, _ = base.step(actions)
                    steps_done = step + 1
                    t = steps_done * step_dt
                    pos = robot.data.root_pos_w.torch.detach().cpu().numpy()
                    yaw = robot.data.heading_w.torch.detach().cpu().numpy()
                    vel_b = robot.data.root_lin_vel_b.torch.detach().cpu().numpy()
                    wz = robot.data.root_ang_vel_b.torch.detach().cpu().numpy()[:, 2]
                    cmd = term.command.detach().cpu().numpy()
                    term_np = terminated.detach().cpu().numpy()
                    trunc_np = truncated.detach().cpu().numpy()
                    for e in range(n):
                        if finished[e]:
                            continue
                        if term_np[e]:
                            causes = "+".join(termination_causes(base, e)) or "?"
                            falls[e].append((t, float(prev_pos[e, 0]), float(prev_pos[e, 1])))
                            fall_causes[e].append(causes)
                            out_of_retries = len(falls[e]) > args_cli.retries
                            log(
                                f"robot {e} fell at t={t:.1f} s at ({prev_pos[e, 0]:.1f}, {prev_pos[e, 1]:.1f}), "
                                f"progress {best_progress[e]:.1f} / {term.routes[e].length:.1f} m, cause {causes}"
                                + (" -> out of retries" if out_of_retries else " -> respawn")
                            )
                            if out_of_retries:
                                failed[e] = "fell"
                                finished[e] = True
                                continue
                        elif trunc_np[e]:
                            # a time-out resets the robot, so its walk ends here: before the arrival it ran out of
                            # time; after it, the arrival stands but the hold was cut short, and the reset pose is
                            # not logged as where it stopped
                            if np.isnan(reached_t[e]):
                                failed[e] = "timeout"
                            finished[e] = True
                            continue
                        if term.goal_reached[e] and np.isnan(reached_t[e]):
                            reached_t[e] = t
                            log(
                                f"robot {e} reached the person at t={t:.1f} s "
                                f"({np.linalg.norm(pos[e, :2] - term.person_xy):.2f} m from them)"
                            )
                        if term.progress_s[e] > best_progress[e] + 0.25:
                            best_progress[e] = term.progress_s[e]
                            best_progress_t[e] = t
                        elif np.isnan(reached_t[e]) and t - best_progress_t[e] > 30.0:
                            failed[e] = "stuck"
                            finished[e] = True
                            log(f"robot {e} made no progress for 30 s at t={t:.1f} s: stuck")
                            continue
                        rows.append(
                            (
                                t, e, *pos[e, :3], yaw[e], *vel_b[e, :2], wz[e], *cmd[e],
                                term.progress_s[e], term.cross_track[e], term.distance_to_goal[e],
                                float(np.linalg.norm(pos[e, :2] - term.person_xy)), len(falls[e]), term.modes[e],
                            )
                        )  # fmt: skip
                        if localizing:  # where the robot thought it was
                            rows[-1] += (
                                float(term.follow_xy[e, 0]),
                                float(term.follow_xy[e, 1]),
                                float(term.follow_yaw[e]),
                            )
                        if not np.isnan(reached_t[e]) and t - reached_t[e] >= args_cli.hold:
                            held[e] = True
                            held_t[e] = t
                            finished[e] = True
                    prev_pos = pos.copy()
                    if sensing is not None:
                        for e in feed_sensing(sensing, step, t, pos, yaw, term, mapper, scanner, finished):
                            best_progress[e], best_progress_t[e] = 0.0, t  # progress counts on the new route
                    if not np.isnan(reached_t[0]):
                        status_text = f"Reached the person in {reached_t[0]:.1f} s"
                    elif failed[0]:
                        status_text = {"fell": "Fell (out of retries)", "timeout": "Out of time", "stuck": "Stuck"}.get(
                            failed[0], failed[0]
                        )
                    if writer is not None and step % stride == 0:
                        try:
                            if cam is not None:
                                cam.update(
                                    pos[0, :3], float(yaw[0]), person=person_w, to_go=float(term.distance_to_goal[0])
                                )
                            frame = capture_frame(base.sim, viz)
                            if frame is not None and frame.any():
                                if overlay is not None:
                                    frame = overlay.draw(
                                        frame,
                                        t=t,
                                        to_go=float(term.distance_to_goal[0]),
                                        speed=float(np.hypot(*vel_b[0, :2])),
                                        falls=len(falls[0]),
                                        status=status_text,
                                        robot_xy=pos[0, :2],
                                    )
                                writer.append_data(frame)
                        except Exception as exc:  # a video problem must not cost the walk
                            log(f"WARNING: video capture failed ({exc}); continuing without video")
                            writer.close()
                            writer = None
                    if step % 250 == 0:
                        log(
                            f"t={t:6.1f} s  progress {term.progress_s[0]:5.1f}/{term.routes[0].length:.1f} m  "
                            f"to go {term.distance_to_goal[0]:5.1f} m  cmd ({cmd[0, 0]:+.2f}, {cmd[0, 1]:+.2f}, "
                            f"{cmd[0, 2]:+.2f})  mode {term.modes[0]}  falls {len(falls[0])}  "
                            + (
                                f"pose error {np.hypot(*(term.follow_xy[0] - pos[0, :2])):.2f} m  "
                                if localizing
                                else ""
                            )
                            + f"wall {time.time() - t_wall:.0f} s"
                        )
                    if finished.all():
                        break
        except KeyboardInterrupt:
            interrupted = "stopped with Ctrl+C"
            log("Ctrl+C: saving what was walked so far")
        except Exception as exc:
            interrupted = f"walk loop error: {type(exc).__name__}: {exc}"
            log(f"ERROR in the walk loop ({type(exc).__name__}: {exc}); saving what was walked so far")
            import traceback

            traceback.print_exc()
            exit_code = 1
        sim_time = steps_done * step_dt
        wall = time.time() - t_wall
        rate = steps_done / max(wall, 1e-6)
        log(f"walk ended after {sim_time:.1f} s sim time ({wall:.0f} s wall, {rate:.0f} steps/s)")

        # ---------------------------------------------------------------------------------- results
        cols = [
            "t", "env", "x", "y", "z", "yaw", "vx_b", "vy_b", "wz_b", "cmd_vx", "cmd_vy", "cmd_wz", "progress_m",
            "cross_track_m", "dist_goal_m", "dist_person_m", "falls", "mode",
        ]  # fmt: skip
        if localizing:
            cols += ["est_x", "est_y", "est_yaw"]
        with open(run_dir / "walk.csv", "w") as fh:
            fh.write(",".join(cols) + "\n")
            for r in rows:
                fh.write(",".join(f"{v:.4f}" if isinstance(v, float | np.floating) else str(v) for v in r) + "\n")
        # the people the simulator spawned: the site's, or on the plain terrain the one placed at the goal
        real_people = ctx["true_people"] or ([goal] if args_cli.plain_terrain else [])
        target = sent_to(real_people, goal)
        outlines = object_outlines(ctx["site_objects"])  # what a robot can run into (none on the plain terrain)
        envs = []
        for e in range(n):
            er = [r for r in rows if r[1] == e]
            xy = np.array([[r[2], r[3]] for r in er]) if er else np.zeros((0, 2))
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) if len(xy) > 1 else np.zeros(0)
            walked = float(np.sum(steps[steps < 0.5]))  # respawn jumps are not walked
            ct = np.abs(np.array([r[13] for r in er])) if er else np.zeros(0)
            spd = np.array([math.hypot(r[6], r[7]) for r in er]) if er else np.zeros(0)
            clear = tmap.sample(tmap.clearance, xy) if len(xy) else np.zeros(0)
            arrived = not np.isnan(reached_t[e])
            outcome = "reached" if arrived else (failed[e] or ("interrupted" if interrupted else "timeout"))
            true_person = nearest_true_person(ctx["true_people"], xy[-1]) if len(xy) else None
            rescued = nearest_true_person(real_people, xy[-1]) if len(xy) else None
            fall_times = [f[0] for f in falls[e]]
            closest, closest_m = closest_approach(xy, outlines)
            strict, strict_reason = strict_success(
                float(reached_t[e]),
                fall_times,
                bool(held[e]),
                None if rescued is None else rescued[1],
                args_cli.success_radius,
            )
            envs.append(
                {
                    "env": e,
                    "success": bool(arrived),  # = arrived; kept under this name so older results compare
                    "arrived": bool(arrived),
                    "strict_success": strict,
                    "strict_failure": strict_reason or None,
                    "hold_completed": bool(held[e]),
                    "falls_after_arrival": falls_after(float(reached_t[e]), fall_times),
                    "success_distance_m": None if rescued is None else round(rescued[1], 3),
                    "outcome": outcome,
                    "time_s": round(float(reached_t[e]), 2) if arrived else round(sim_time, 2),
                    "walked_length_m": round(walked, 2),
                    "falls": len(falls[e]),
                    "fall_events": [
                        {"t": round(f[0], 2), "x": round(f[1], 2), "y": round(f[2], 2), "cause": c}
                        for f, c in zip(falls[e], fall_causes[e], strict=False)
                    ],
                    "final_distance_to_person_m": round(float(er[-1][15]), 3) if er else None,
                    "final_distance_to_goal_m": round(float(er[-1][14]), 3) if er else None,
                    "final_distance_to_true_person_m": None if true_person is None else round(true_person[1], 3),
                    "progress_m": round(float(best_progress[e]), 2),
                    "cross_track_mean_m": round(float(np.mean(ct)), 3) if len(ct) else None,
                    "cross_track_max_m": round(float(np.max(ct)), 3) if len(ct) else None,
                    "mean_speed_mps": round(float(np.mean(spd)), 3) if len(spd) else None,
                    "min_clearance_m": round(float(np.nanmin(clear)), 3) if len(clear) else None,
                    "closest_object": closest,
                    "closest_object_m": round(closest_m, 3) if closest is not None else None,
                    "objects_touched": contacts(xy, outlines, CONTACT_DISTANCE_M),
                }
            )
            # how it stopped next to the real person it was sent to (whoever else stands nearer)
            envs[-1].update(stop_metrics(er, tmap, float(reached_t[e]), float(held_t[e]), target))
            if sensing is not None:  # what the robot sensed, up to its last step in the walk
                envs[-1].update(sensing.robot_summary(e, until_t=er[-1][0] if er else None))
        e0 = envs[0]
        reached = [e for e in envs if e["success"]]
        summary = {
            **e0,
            "robot": profile.name,
            "planned_length_m": round(plan.length_m, 2),
            "approach": None if plan.approach is None else plan.approach.to_dict(),
            "approach_cfg": None if ctx["approach_cfg"] is None else ctx["approach_cfg"].to_dict(),
            "robots": n,
            "success_rate": round(len(reached) / n, 3),
            "strict_success_rate": round(sum(e["strict_success"] for e in envs) / n, 3),
            "strict_successes": int(sum(e["strict_success"] for e in envs)),
            "arrivals": len(reached),
            "success_radius_m": args_cli.success_radius,
            "hold_s": args_cli.hold,
            "sar_seed": None if args_cli.plain_terrain else args_cli.sar_seed,
            "falls_total": int(sum(e["falls"] for e in envs)),
            "contact_distance_m": CONTACT_DISTANCE_M if outlines else None,
            "robots_touching_objects": int(sum(bool(e["objects_touched"]) for e in envs)),
            "time_s_reached": [e["time_s"] for e in reached] if n > 1 else None,
            "envs": envs if n > 1 else None,
            "person_xy": [round(goal.x, 3), round(goal.y, 3)],
            "goal_pin": goal.to_dict(),
            "goal_check": ctx["goal_check"],
            "start_xy": [round(float(v), 3) for v in ctx["start"]],
            "map": ctx["source"],
            "task": profile.task,
            "physics": profile.physics,
            "physics_settings": physics_settings,
            "checkpoint": str(Path(profile.checkpoint).expanduser().resolve()),
            "policy_kind": policy_kind,
            "cruise_speed_mps": profile.cruise_speed,
            "lookahead_m": profile.lookahead_m,
            "retries": args_cli.retries,
            "sim_time_s": round(sim_time, 2),
            "wall_time_s": round(wall, 1),
            "interrupted": interrupted,
            "plan": plan.to_dict(),
            "created": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
        }
        if sensing is not None:
            until = [next((r[0] for r in reversed(rows) if r[1] == e), None) for e in range(n)]
            summary["sensing"] = {**sensing.summary(until), "sensor": sensor_description(mapper, scanner, sensing)}
        if args_cli.record_video:
            summary["video"] = {
                "file": "rescue.mp4",
                "fps": fps,
                "stride": stride,
                "speedup": playback_speedup(fps, step_dt, stride),
                "camera": args_cli.camera,
            }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        text = format_summary(summary)
        (run_dir / "summary.txt").write_text(text + "\n")
        print(text, flush=True)
        # figure of the walk (robot 0)
        try:
            from drone_lab.teaming.plots import plot_walk

            er = [r for r in rows if r[1] == 0]
            walk_d = {
                "t": np.array([r[0] for r in er]),
                "x": np.array([r[2] for r in er]),
                "y": np.array([r[3] for r in er]),
                "speed": np.array([math.hypot(r[6], r[7]) for r in er]),
                "cmd_vx": np.array([r[9] for r in er]),
                "dist_goal": np.array([r[14] for r in er]),
                "falls": falls[0],
            }
            plot_walk(
                tmap,
                plan,
                walk_d,
                run_dir / "walk.png",
                pins=ctx["pins"],
                goal_pin=goal,
                summary=summary,
                theme=args_cli.theme,
                robot=profile.name,
            )
            log(f"wrote {run_dir / 'walk.png'}")
        except Exception as exc:
            log(f"WARNING: walk figure failed ({exc})")
        if sensing is not None:
            try:
                plot_robot_sensing(ctx, run_dir, sensing, [r for r in rows if r[1] == 0], summary, profile)
                log(f"wrote {run_dir / 'sensing.png'}")
            except Exception as exc:  # a figure must not cost the walk's results
                log(f"WARNING: sensing figure failed ({exc})")
        if writer is not None:
            try:
                if not args_cli.no_cards and (run_dir / "walk.png").is_file():
                    for fr in card_frames(run_dir / "walk.png", tuple(args_cli.video_size), 4.0, fps):
                        writer.append_data(fr)
                writer.close()
                log(f"wrote {run_dir / 'rescue.mp4'} ({(run_dir / 'rescue.mp4').stat().st_size / 1e6:.1f} MB)")
                share = write_share_copy(run_dir / "rescue.mp4", run_dir / "rescue_share.mp4")
                if share is not None:
                    log(f"wrote {share} ({share.stat().st_size / 1e6:.1f} MB, x264 crf {SHARE_CRF}: for sharing)")
            except Exception as exc:
                log(f"WARNING: closing the video failed ({exc})")
        try:
            env.close()
        except Exception as exc:
            log(f"WARNING: env.close() failed ({exc})")
        # still inside launch_simulation: closing Kit ends the process (fast shutdown); nothing may follow
        log(f"done: {run_dir}")
        if interrupted and interrupted.startswith("stopped"):
            raise KeyboardInterrupt
    return exit_code


def _value(v: float | None, digits: int, unit: str) -> str:
    return "-" if v is None else f"{v:.{digits}f}{unit}"


def stop_lines(s: dict) -> list[str]:
    """The lines of ``summary.txt`` on the stop next to the person: the planned approach, and robot 0's stand-off
    from the person's outline, heading error and closest body gap (empty for a summary without them)."""
    lines = []
    if "approach" in s:
        a = s["approach"]
        if a:
            flaws = f" ({', '.join(a['flaws'])})" if a.get("flaws") else ""
            lines.append(
                f"  approach         : a {a['leg_m']:.1f} m straight leg to a stop {a['stand_off_m']:.2f} m from the "
                f"person's footprint, facing them{flaws}"
            )
        elif s.get("approach_cfg"):  # asked for, but no stop passed the rules
            lines.append(
                f"  approach         : none, no stop {s['approach_cfg']['stand_off_m']:g} m or more from the person's "
                "footprint passes the rules: the planned route ends at the free cell nearest them"
            )
        else:
            lines.append("  approach         : none, the route ends at the free cell nearest the person")
    if "stand_off_m" in s:
        lines.append(
            f"  next to person   : stand-off {_value(s['stand_off_m'], 2, ' m')} from their outline, heading "
            f"{_value(s.get('facing_error_deg'), 1, ' deg')} off their centre, closest body gap "
            f"{_value(s.get('body_gap_min_m'), 2, ' m')}"
        )
    return lines


def pooled_stop_line(envs: list[dict]) -> str | None:
    """The robots' stand-offs, heading errors and closest body gap in one line of ``summary.txt`` (None when no robot
    has them)."""

    def values(key: str) -> list[float]:
        return [float(e[key]) for e in envs if e.get(key) is not None]

    stand_off, facing, gaps = values("stand_off_m"), values("facing_error_deg"), values("body_gap_min_m")
    parts = []
    if stand_off:
        parts.append(f"stand-off {min(stand_off):.2f}-{max(stand_off):.2f} m ({len(stand_off)} robots)")
    if facing:
        parts.append(f"heading error at most {max(facing):.1f} deg")
    if gaps:
        parts.append(f"closest body gap {min(gaps):.2f} m")
    return "  stops            : " + ", ".join(parts) if parts else None


def format_summary(s: dict) -> str:
    falls = f"{s['falls']}" + (f" at {[(f['x'], f['y']) for f in s['fall_events']]}" if s["falls"] else "")
    stopped = "-"
    if s.get("final_distance_to_person_m") is not None:
        stopped = f"{s['final_distance_to_person_m']} m from the person"
        if s.get("goal_check") and s.get("final_distance_to_true_person_m") is not None:
            stopped += f" ({s['final_distance_to_true_person_m']} m from the real person's centre)"
    radius = s.get("success_radius_m")
    if s.get("strict_success"):
        strict = f"yes (held {s.get('hold_s')} s without a fall, within {radius} m of a real person)"
    else:
        strict = f"no ({s.get('strict_failure')}; radius {radius} m, hold {s.get('hold_s')} s)"
    lines = [
        f"Rescue finale ({s['robot']})",
        f"  outcome          : {s['outcome']}{' (arrived)' if s['success'] else ''}",
        f"  strict success   : {strict}",
        f"  time             : {s['time_s']:.1f} s" + ("" if s["success"] else " (not arrived)"),
        f"  path length      : planned {s['planned_length_m']:.1f} m, walked {s['walked_length_m']:.1f} m",
        f"  falls            : {falls}",
        f"  stopped          : {stopped}",
        *stop_lines(s),
        f"  cross-track      : mean {s['cross_track_mean_m']} m, max {s['cross_track_max_m']} m",
        f"  mean speed       : {s['mean_speed_mps']} m/s (cruise {s['cruise_speed_mps']} m/s)",
        f"  min clearance    : {s['min_clearance_m']} m to the nearest no-go cell (planning map)",
        f"  physics / policy : {s['physics']} / {Path(s['checkpoint']).name} ({s['policy_kind']})",
        f"  sim / wall time  : {s['sim_time_s']:.1f} s / {s['wall_time_s']:.0f} s",
    ]
    if s.get("goal_check"):
        g = s["goal_check"]
        lines.append(f"  drone's pin      : {g['true_person']} ({g['pose']}), {g['pin_error_m']} m from their centre")
    if s.get("closest_object") is not None:
        touched = s.get("objects_touched") or []
        lines.append(
            f"  closest object   : {s['closest_object']}, {s['closest_object_m']} m from the robot's centre"
            + (f"; touched {', '.join(touched)}" if touched else "")
        )
    sensing = s.get("sensing") or {}
    if sensing.get("replan"):
        lines.append(
            f"  own map          : {s.get('replans', 0)} new route(s), {s.get('mapped_obstacle_cells')} cells found "
            f"blocked, {s.get('cleared_obstacle_cells')} of the drone's obstacle cells seen open"
        )
    if sensing.get("localize"):
        loc = s.get("localization") or {}
        lines.append(
            f"  pose estimate    : {sensing['localize']}: error {loc.get('error_mean_m')} m on average, "
            f"{loc.get('error_max_m')} m at most, {loc.get('error_final_m')} m at the end; matches {loc.get('matches')}"
            + (f", object matches {loc['object_matches']}" if "object_matches" in loc else "")
        )
    if s.get("robots", 1) > 1:
        times = s.get("time_s_reached") or []
        span = f", {min(times):.1f}-{max(times):.1f} s" if times else ""
        arrivals = s.get("arrivals", round(s["success_rate"] * s["robots"]))
        lines.append(
            f"  robots           : {s['robots']}, arrived {100 * s['success_rate']:.0f} % "
            f"({arrivals}/{s['robots']}{span}), {s['falls_total']} fall(s) in total"
        )
        if "strict_success_rate" in s:
            reasons = [e["strict_failure"] for e in s.get("envs") or [] if e.get("strict_failure")]
            why = ", ".join(f"{reasons.count(r)} {r}" for r in sorted(set(reasons)))
            lines.append(
                f"  strict successes : {100 * s['strict_success_rate']:.0f} % "
                f"({s['strict_successes']}/{s['robots']})" + (f"; not: {why}" if why else "")
            )
        pooled = pooled_stop_line(s.get("envs") or [])
        if pooled is not None:
            lines.append(pooled)
        if s.get("contact_distance_m") is not None:
            lines.append(
                f"  touching objects : {s['robots_touching_objects']} of {s['robots']} robots came within "
                f"{s['contact_distance_m']} m of an object"
            )
        if sensing.get("replan"):
            lines.append(
                f"  new routes       : {sensing['replans_total']} in total, {sensing['robots_replanned']} robot(s) "
                f"planned again; {sensing['mapped_obstacle_cells_mean']} cells found blocked per robot on average"
            )
        if sensing.get("localization_error_mean_m") is not None:
            lines.append(
                f"  pose estimates   : error {sensing['localization_error_mean_m']} m on average, "
                f"{sensing['localization_error_final_mean_m']} m at the end on average, "
                f"{sensing['localization_error_max_m']} m at most"
            )
    if s.get("interrupted"):
        lines.append(f"  interrupted      : {s['interrupted']}")
    return "\n".join(lines)


def main() -> int:
    if not 0.0 <= args_cli.standoff < math.inf:
        sys.exit("[rescue] --standoff S: S is how far from the person to stop [m] (0: at the free cell nearest them)")
    profile = robot_profile()
    run_dir = resolve_run_dir(args_cli.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"run directory: {run_dir}")
    log(f"robot: {profile.name} ({profile.task}, {profile.physics})")
    if (args_cli.replan or args_cli.localize) and (args_cli.plan_only or args_cli.tour is not None):
        log("--replan / --localize act while the robot walks: the plan alone does not use them")
    if args_cli.tour is not None:
        return build_tour(run_dir, profile)
    ctx = build_plan(run_dir, profile)
    if not ctx["plan"].success:
        log(f"no route: {ctx['plan'].message}")
        return 2
    if args_cli.plan_only:
        return 0
    return walk(ctx, run_dir, profile)


if __name__ == "__main__":
    sys.exit(main())
