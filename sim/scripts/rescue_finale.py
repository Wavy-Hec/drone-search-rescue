"""Walk to a person the drone found: plan a route on the drone's map, then walk it in Isaac Sim.

    python scripts/rescue_finale.py --plan_only                 # only the route, no simulator
    python scripts/rescue_finale.py --report DIR --video        # on the drone's map and pins, with a video
    python scripts/rescue_finale.py --tour 4                    # one route past four people, no simulator

Results go to ``runs/<out>/``. Trailing ``key=value`` words override the task's config, for example
``env.commands.base_velocity.lateral_gain=0.8``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# ahead of any other installed copy: this package and the custom quadruped's from the same repository
for _src in (PROJECT_ROOT.parent / "quadruped" / "src", PROJECT_ROOT / "src"):
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from isaaclab.app import add_launcher_args, launch_simulation

from drone_lab.teaming.finale.log import log
from drone_lab.teaming.finale.plan import GOAL_BAND_M, RescuePlan, person_pose, plan_rescue
from drone_lab.teaming.finale.sensing import WalkSensing
from drone_lab.teaming.finale.site import DEFAULT_START
from drone_lab.teaming.finale.summary import format_summary, summarize_walk
from drone_lab.teaming.finale.tour import run_tour
from drone_lab.teaming.finale.video import WalkVideo, open_walk_video, overview_camera
from drone_lab.teaming.finale.walk_log import RobotStates, WalkLog
from drone_lab.teaming.localization import LocalizerCfg, ObjectMatchCfg, OdometryDriftCfg
from drone_lab.teaming.onboard import OnboardCfg
from drone_lab.teaming.online_map import RobotMapCfg
from drone_lab.teaming.plots import plot_walk
from drone_lab.teaming.replan import ReplanCfg
from drone_lab.teaming.robots import ROBOTS, RobotProfile

# the options a tour hands on to the command of each leg
LEG_OPTIONS = (
    "robot", "report", "elevation", "grid", "gcs_layer", "pins", "all_pins", "ground_truth", "sar_seed",
    "plain_terrain", "resolution", "no_apron", "obstacle_height", "no_surface_obstacles", "max_goal_snap",
    "person_pose", "max_slope", "max_climb", "max_step", "max_roughness", "robot_radius", "cross_slope_weight",
    "task", "checkpoint", "physics_backend", "speed", "lookahead",
)  # fmt: skip
PATH_OPTIONS = ("report", "elevation", "grid", "pins", "checkpoint")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--robot",
        choices=tuple(ROBOTS),
        default=next(iter(ROBOTS)),
        help="custom_rubble: the custom quadruped with its rubble policy. custom: the same robot with its older "
        "policy. go2: the Unitree Go2 on Newton, needs --checkpoint.",
    )
    parser.add_argument("--out", type=str, default=None, help="Run name under runs/, or a path.")
    parser.add_argument("--theme", choices=("light", "dark"), default="light", help="Colours of the figures.")
    add_map_options(parser)
    add_plan_options(parser)
    add_walk_options(parser)
    add_sensing_options(parser)
    add_video_options(parser)
    add_launcher_args(parser)
    return parser


def add_map_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("map and pins (default: the terrain and people of the simulated site)")
    group.add_argument(
        "--report",
        "--run",
        dest="report",
        type=str,
        default=None,
        help="Folder of a drone mission: a ground station run (maps/, detections.json) or a survey run "
        "(elevation_map.npy).",
    )
    group.add_argument("--elevation", type=str, default=None, help="An elevation map (.npy) instead of --report.")
    group.add_argument("--grid", type=str, default=None, help="Its grid as JSON, if there is none next to it.")
    group.add_argument("--gcs_layer", choices=("mean", "max", "min"), default="mean", help="Ground station map layer.")
    group.add_argument("--pins", type=str, default=None, help="Pins as JSON (default: the report's, else the site's).")
    group.add_argument("--all_pins", action="store_true", help="Also use unconfirmed pins.")
    group.add_argument("--ground_truth", action="store_true", help="Plan on the true terrain (the default).")
    group.add_argument("--sar_seed", type=int, default=0, help="Seed of the disaster site the drone flew over.")
    group.add_argument("--plain_terrain", action="store_true", help="Only the terrain, with one person at the goal.")
    group.add_argument("--resolution", type=float, default=0.25, help="Cell size on the true terrain [m].")
    group.add_argument("--no_apron", action="store_true", help="Do not add the site's flat border to a drone map.")
    group.add_argument(
        "--obstacle_height",
        type=float,
        default=0.2,
        help="What stands more than this above the terrain is an obstacle [m], if the report has a surface map.",
    )
    group.add_argument("--no_surface_obstacles", action="store_true", help="Only the pins are obstacles.")


def add_plan_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("plan")
    group.add_argument(
        "--start",
        type=float,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help=f"Start of the robot [m] (default: the landing pad, else {DEFAULT_START}).",
    )
    group.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"), help="Put a person here [m].")
    group.add_argument(
        "--goal_pin",
        type=str,
        default=None,
        help="Go to this pin (default: the first reachable person, lying ones {:g}-{:g} m away first).".format(
            *GOAL_BAND_M
        ),
    )
    group.add_argument("--max_goal_snap", type=float, default=2.5, help="Farthest stop from a person's centre [m].")
    group.add_argument(
        "--standoff",
        type=float,
        default=None,
        metavar="S",
        help="Stop S m from the person, facing them at the end of a straight leg, or a little further out where the "
        "ground does not allow it. 0: stop at the free cell nearest them (default: "
        + ", ".join(f"{p.stand_off_m:g} for {key}" for key, p in ROBOTS.items())
        + ", always 0 for --tour).",
    )
    group.add_argument(
        "--person_pose", choices=("lying", "standing"), default="lying", help="Pose of a person whose pin has none."
    )
    group.add_argument("--max_slope", type=float, default=None, help="Steepest walkable slope [deg].")
    group.add_argument("--max_climb", type=float, default=None, help="Steepest slope it may walk up [deg].")
    group.add_argument("--max_step", type=float, default=None, help="Highest walkable step [m].")
    group.add_argument("--max_roughness", type=float, default=None, help="Roughest ground [m RMS].")
    group.add_argument("--robot_radius", type=float, default=None, help="Clearance of the robot's centre [m].")
    group.add_argument("--cross_slope_weight", type=float, default=None, help="Extra cost across a slope (0: none).")
    group.add_argument("--plan_only", action="store_true", help="Write the plan and stop, without the simulator.")
    group.add_argument(
        "--tour",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="N",
        help="Plan one route past the N nearest reachable people (all without N) in the cheapest order, write "
        "tour.png, tour.json and tour_legs.sh, and stop.",
    )
    group.add_argument("--tour_footprints", action="store_true", help="Footprints as in --tour, for tour_legs.sh.")


def add_walk_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("walk")
    group.add_argument("--task", type=str, default=None, help="Rescue task (default: the robot's).")
    group.add_argument("--checkpoint", type=str, default=None, help="RSL-RL or TorchScript policy (else the robot's).")
    group.add_argument(
        "--physics",
        dest="physics_backend",  # launch_simulation() would act on an option named "physics"
        choices=("newton_mjwarp", "isaacsim_physx"),
        default=None,
        help="Physics engine (default: the one the robot's policy walks on).",
    )
    group.add_argument("--speed", type=float, default=None, help="Cruise speed [m/s], 0 to 1.")
    group.add_argument("--lookahead", type=float, default=None, help="Look-ahead of the path follower [m].")
    group.add_argument("--retries", type=int, default=2, help="Falls allowed. The robot goes on where it fell.")
    group.add_argument("--max_time", type=float, default=None, help="Give up after this much simulated time [s].")
    group.add_argument("--hold", type=float, default=2.0, help="Keep standing at the person for this long [s].")
    group.add_argument(
        "--success_radius",
        type=float,
        default=2.5,
        help="A strict success stops this close to a real person's centre [m].",
    )
    group.add_argument("--num_envs", type=int, default=1, help="Robots that walk the same route at once.")
    group.add_argument("--seed", type=int, default=0, help="Seed of the simulation.")


def add_sensing_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("the robot's own sensing (walk only)")
    group.add_argument("--replan", action="store_true", help="Map with a range sensor, plan again when blocked.")
    group.add_argument(
        "--localize",
        nargs="?",
        const="map",
        default=None,
        choices=("map", "odometry"),
        help="Walk by a pose estimate instead of the true pose: drifting odometry, corrected on the drone's map "
        "(map, the default) or not (odometry).",
    )
    group.add_argument("--no_object_match", action="store_true", help="With --localize map, match only the ground.")
    group.add_argument(
        "--odometry_drift",
        type=float,
        default=1.0,
        help="Scale of the odometry's drift. 1: about 3 %% in speed and 0.2 deg/s in heading. 0: none.",
    )


def add_video_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("video")
    group.add_argument("--video", dest="record_video", action="store_true", help="Record rescue.mp4.")
    group.add_argument("--camera", choices=("follow", "overview"), default="follow", help="Camera of the video.")
    group.add_argument("--video_fps", type=int, default=25, help="Frame rate (25 is real time with stride 2).")
    group.add_argument("--video_stride", type=int, default=2, help="Capture every N-th step of 0.02 s.")
    group.add_argument("--video_size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    group.add_argument("--no_cards", action="store_true", help="No figures at the start and the end of the video.")


def check_options(args: argparse.Namespace) -> None:
    """Fill in the default of ``--standoff`` and refuse options that contradict each other."""
    if args.standoff is None:
        args.standoff = 0.0 if args.tour is not None else ROBOTS[args.robot].stand_off_m
    if not 0.0 <= args.standoff < math.inf:
        sys.exit("[rescue] --standoff S: S is how far from the person to stop [m] (0: at the free cell nearest them)")
    if (args.report or args.elevation) and args.ground_truth:
        sys.exit("[rescue] --ground_truth plans on the ground truth: drop --report / --elevation (or the flag)")
    if args.tour is None:
        return
    if args.goal is not None or args.goal_pin is not None:
        sys.exit("[rescue] --tour visits the person pins: drop --goal / --goal_pin (or the flag)")
    if args.tour < 0:
        sys.exit("[rescue] --tour N: N is a number of people (0 or no N: all of them)")
    if args.standoff > 0.0:
        sys.exit("[rescue] a tour stops at the free cell nearest each person: drop --standoff (or --tour)")


def robot_profile(args: argparse.Namespace) -> RobotProfile:
    """The chosen robot with the options that override its settings."""
    base = ROBOTS[args.robot]
    limits = {
        "max_slope_deg": args.max_slope,
        "max_climb_deg": args.max_climb,
        "max_step_m": args.max_step,
        "max_roughness_m": args.max_roughness,
        "robot_radius_m": args.robot_radius,
        "w_cross_slope": args.cross_slope_weight,
    }
    return replace(
        base,
        task=args.task or base.task,
        checkpoint=args.checkpoint or base.checkpoint,
        physics=args.physics_backend or base.physics,
        cruise_speed=base.cruise_speed if args.speed is None else args.speed,
        lookahead_m=base.lookahead_m if args.lookahead is None else args.lookahead,
        traversability=replace(base.traversability, **{k: v for k, v in limits.items() if v is not None}),
    )


def onboard_cfg(args: argparse.Namespace) -> OnboardCfg:
    return OnboardCfg(
        replan=args.replan,
        localize=args.localize,
        match_objects=not args.no_object_match,
        map=RobotMapCfg(obstacle_height_m=args.obstacle_height),
        replanning=ReplanCfg(max_goal_snap_m=args.max_goal_snap),
        drift=OdometryDriftCfg().scaled(args.odometry_drift),
        localizer=LocalizerCfg(objects=ObjectMatchCfg(min_height_m=args.obstacle_height)),
        seed=args.seed,
    )


def leg_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    """This script and the :data:`LEG_OPTIONS` that differ from their defaults, for ``tour_legs.sh``."""
    words = [str(Path(__file__).resolve())]
    for name in LEG_OPTIONS:
        value = getattr(args, name)
        if value == parser.get_default(name):
            continue
        words.append("--physics" if name == "physics_backend" else f"--{name}")
        if name in PATH_OPTIONS:  # absolute, so that the legs run from anywhere
            words.append(str(Path(value).expanduser().resolve()))
        elif value is not True:
            words.append(str(value))
    return words


def resolve_run_dir(out: str | None) -> Path:
    if out and ("/" in out or out.startswith("~")):
        return Path(out).expanduser().resolve()
    return PROJECT_ROOT / "runs" / (out or f"{datetime.now():%Y%m%d_%H%M%S}_rescue")


def configure_env(env_cfg, args: argparse.Namespace, profile: RobotProfile, plan: RescuePlan, max_time: float) -> None:
    """Put the route, the site and the options into the task's config."""
    from drone_lab.tasks.rescue.rescue_env_cfg import (
        add_mapping_sensor,
        add_sar_site,
        person_asset_cfg,
        use_plain_terrain,
    )

    route, goal = plan.route.path_xy, plan.goal
    cmd = env_cfg.commands.base_velocity
    cmd.path_xy = np.round(route, 4).tolist()
    cmd.path_z = None  # the heights come from the simulated terrain, which is exact
    cmd.final_leg_m = plan.final_leg_m
    cmd.person_xy = (goal.x, goal.y)
    cmd.cruise_speed = profile.cruise_speed
    cmd.lookahead_m = profile.lookahead_m
    cmd.respawn_on_fall = args.retries > 0
    env_cfg.scene.num_envs = args.num_envs
    if args.num_envs > 1:
        env_cfg.events.reset_base.params.update({"xy_jitter": 0.15, "yaw_jitter": 0.15})
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = max_time + 30.0
    # The task resets a robot a while after it arrived. That has to come after the hold, or the start of the route would
    # be logged as the place where it stopped.
    goal_reached = env_cfg.terminations.goal_reached.params
    goal_reached["hold_s"] = max(goal_reached["hold_s"], args.hold + 1.0)

    if args.plain_terrain:
        # across the end of the route, so that the robot walks up to the person's side
        dx, dy = route[-1] - route[max(0, len(route) - 6)] if len(route) > 1 else (1.0, 0.0)
        z = float(np.nan_to_num(plan.tmap.height_at(goal.xy[None])[0], nan=0.0))
        lying = person_pose(goal, args.person_pose) == "lying"
        use_plain_terrain(env_cfg, person_asset_cfg((goal.x, goal.y), z, lying=lying, yaw=math.atan2(dy, dx)))
    elif getattr(env_cfg.scene, "sar_site", None) is not None:
        env_cfg.scene.sar_site.spawn.seed = args.sar_seed
    else:
        add_sar_site(env_cfg, args.sar_seed)

    # the range sensor is also needed to match objects (the condition of OnboardSensing.matching_objects)
    matches_objects = args.localize == "map" and not args.no_object_match and plan.site.obstacles is not None
    if args.replan or matches_objects:
        add_mapping_sensor(env_cfg, plan.site.objects)
    if args.record_video:
        configure_video(env_cfg, args, plan)


def configure_video(env_cfg, args: argparse.Namespace, plan: RescuePlan) -> None:
    """Add the window the video is recorded from, hidden unless it was asked for (``--viz kit``)."""
    from isaaclab_visualizers.kit import KitVisualizerCfg

    open_window = "kit" in (args.visualizer or [])
    width, height = args.video_size
    eye, lookat = overview_camera(plan.route)
    env_cfg.sim.visualizer_cfgs = [
        KitVisualizerCfg(
            headless=not open_window,
            window_width=width,
            window_height=height,
            eye=eye,
            lookat=lookat,
            background_color=None,  # the sky instead of a flat colour
        )
    ]
    args.enable_cameras = True
    if not open_window:
        args.headless = True


def load_policy(checkpoint: str, env, device: str, task: str):
    """``(policy, kind)`` from a TorchScript file or an RSL-RL checkpoint; ``policy(obs)`` gives the actions."""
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
    except Exception:  # not a TorchScript file, so it is a training checkpoint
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


def walk(
    args: argparse.Namespace, hydra_overrides: list[str], profile: RobotProfile, plan: RescuePlan, run_dir: Path
) -> None:
    """Walk the route in the simulator and write the results, also after an error or Ctrl+C, which are raised again."""
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401  (registers the tasks)

    max_time = args.max_time or (90.0 + 3.0 * plan.route.length_m / max(profile.cruise_speed, 0.1))
    overrides = [*hydra_overrides, f"physics={profile.physics}"]
    env_cfg = parse_env_cfg(profile.task, device=args.device, num_envs=args.num_envs, overrides=overrides)
    configure_env(env_cfg, args, profile, plan, max_time)
    external_forces = getattr(env_cfg.sim.physics, "enable_external_forces_every_iteration", None)
    physics_settings = {
        "use_newton_actuators": env_cfg.sim.use_newton_actuators,
        "enable_external_forces_every_iteration": external_forces,
    }
    log(
        f"robot {profile.name}: task {profile.task}, physics {type(env_cfg.sim.physics).__name__} ({profile.physics}, "
        f"{physics_settings}), {env_cfg.scene.num_envs} env(s), dt {env_cfg.sim.dt} x {env_cfg.decimation}, "
        f"max time {max_time:.0f} s"
    )

    error = interrupted = None
    with launch_simulation(env_cfg, args):
        env = gym.make(profile.task, cfg=env_cfg)
        base = env.unwrapped
        policy, policy_kind = load_policy(profile.checkpoint, base, base.device, profile.task)
        log(f"policy: {profile.checkpoint} ({policy_kind})")
        term = base.command_manager.get_term("base_velocity")
        print(str(term), flush=True)
        sensing = WalkSensing(onboard_cfg(args), plan, base, term) if args.replan or args.localize else None
        video = open_walk_video(args, plan, profile, run_dir, base, term) if args.record_video else None

        obs, _ = base.reset()
        walk_log = WalkLog(
            term,
            base.scene["robot"].data.root_pos_w.torch.detach().cpu().numpy(),
            base.step_dt,
            retries=args.retries,
            hold_s=args.hold,
            localizing=args.localize is not None,
        )
        started = time.time()
        try:
            with torch.inference_mode():
                run_steps(base, policy, obs, walk_log, sensing, video, math.ceil(max_time / base.step_dt))
        except KeyboardInterrupt as exc:
            error, interrupted = exc, "stopped with Ctrl+C"
            log("Ctrl+C: saving what was walked so far")
        except Exception as exc:
            error, interrupted = exc, f"walk loop error: {type(exc).__name__}: {exc}"
            log(
                f"ERROR in the walk loop ({type(exc).__name__}: {exc}); saving what was walked so far, "
                "the traceback follows at the end"
            )
        wall = time.time() - started
        rate = walk_log.steps / max(wall, 1e-6)
        log(f"walk ended after {walk_log.time_s:.1f} s sim time ({wall:.0f} s wall, {rate:.0f} steps/s)")

        walk_log.write_csv(run_dir / "walk.csv")  # first, so that no error below can cost the walk
        summary = {
            **summarize_walk(args, profile, plan, walk_log, interrupted),
            "physics_settings": physics_settings,
            "policy_kind": policy_kind,
            "wall_time_s": round(wall, 1),
        }
        save_results(args, profile, plan, walk_log, sensing, summary, run_dir)
        if video is not None:
            video.finish()
        try:
            env.close()
        except Exception as exc:
            log(f"WARNING: env.close() failed ({exc})")
        # Leaving the "with" closes Isaac Sim, and that ends the process: nothing may follow.
        log(f"done: {run_dir}")
        if error is not None:
            raise error  # for the exit status: 1 after an error, 130 after Ctrl+C


def run_steps(
    env, policy, obs: dict, walk_log: WalkLog, sensing: WalkSensing | None, video: WalkVideo | None, max_steps: int
) -> None:
    """Walk until every robot has finished or the time is up."""
    started = time.time()
    for step in range(max_steps):
        obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]))
        walk_log.steps = step + 1
        t = walk_log.time_s
        states = RobotStates.read(env, walk_log.term.command, terminated, truncated)
        walk_log.update(states)
        if sensing is not None:
            for robot in sensing.update(step, t, states.pos, states.yaw, walk_log.walking):
                walk_log.robots[robot].start_new_route(t)
        if video is not None:
            video.capture(step, t, states, walk_log.robots[0])
        if step % 250 == 0:
            log(f"{walk_log.progress_line(states)}  wall {time.time() - started:.0f} s")
        if not walk_log.walking.any():
            return


def save_results(
    args: argparse.Namespace,
    profile: RobotProfile,
    plan: RescuePlan,
    walk_log: WalkLog,
    sensing: WalkSensing | None,
    summary: dict,
    run_dir: Path,
) -> None:
    """Write ``summary.json`` and ``summary.txt``, then the figures of robot 0."""
    if sensing is not None:
        sensing.add_results(summary, walk_log)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    text = format_summary(summary)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(text, flush=True)

    # a figure that fails is only logged, so that the video still gets finished
    try:
        plot_walk(
            plan.tmap,
            plan.route,
            walk_log.plot_data(robot=0),
            run_dir / "walk.png",
            pins=plan.pins,
            goal_pin=plan.goal,
            summary=summary,
            theme=args.theme,
            robot=profile.name,
        )
        log(f"wrote {run_dir / 'walk.png'}")
    except Exception as exc:
        log(f"WARNING: walk figure failed ({exc})")
    if sensing is None:
        return
    try:
        sensing.plot(run_dir / "sensing.png", profile, walk_log, summary, args.theme)
        log(f"wrote {run_dir / 'sensing.png'}")
    except Exception as exc:
        log(f"WARNING: sensing figure failed ({exc})")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args, hydra_overrides = parser.parse_known_args(argv)
    check_options(args)
    profile = robot_profile(args)
    run_dir = resolve_run_dir(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"run directory: {run_dir}")
    log(f"robot: {profile.name} ({profile.task}, {profile.physics})")
    if (args.replan or args.localize) and (args.plan_only or args.tour is not None):
        log("--replan / --localize act while the robot walks: the plan alone does not use them")
    if args.tour is not None:
        return run_tour(args, profile, run_dir, leg_command(args, parser))
    plan = plan_rescue(args, profile, run_dir)
    if not plan.route.success:
        log(f"no route: {plan.route.message}")
        return 2
    if args.plan_only:
        return 0
    walk(args, hydra_overrides, profile, plan, run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
