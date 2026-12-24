"""Fly a survey in Isaac Sim with a trained policy, map the terrain with downward rays, and score the map.

    python scripts/survey_map.py --checkpoint <run>/exported/policy.pt --pattern lawnmower --video --out lawnmower
    python scripts/survey_map.py --checkpoint <run>/exported/policy.pt --print_config    # no simulator

Ctrl+C or an error during the flight still saves what was logged so far. Further ``key=value`` arguments change the
task config, for example ``env.commands.survey_target.turn=square``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

from drone_lab.mapping import REDUCERS
from drone_lab.paths import PATTERNS

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--checkpoint", type=str, required=True, help="Exported policy (policy.pt) or training checkpoint (model_*.pt)."
)
parser.add_argument("--task", type=str, default="DroneLab-Survey-ARL-Robot-1-v0", help="Survey task id.")
# the survey options without a default leave the value of the task config alone
parser.add_argument("--pattern", choices=PATTERNS, default=None, help="Survey pattern (default lawnmower).")
parser.add_argument(
    "--altitude", type=float, default=None, help="Clearance above the highest terrain point [m] (default 4)."
)
parser.add_argument("--spacing", type=float, default=None, help="Distance between lines or rings [m] (default 4).")
parser.add_argument("--speed", type=float, default=None, help="Carrot speed [m/s] (default 1).")
parser.add_argument(
    "--max_lead", type=float, default=None, help="Farthest the carrot gets ahead [m] (default 1, as in training)."
)
parser.add_argument(
    "--waypoints", type=str, default=None, help="Fly the points of this CSV or JSON file instead: x,y or x,y,z."
)
parser.add_argument("--turn", choices=("round", "square"), default=None, help="Lawnmower turns (default round).")
parser.add_argument("--direction", choices=("x", "y"), default=None, help="Direction of the lines (default x).")
parser.add_argument("--num_envs", type=int, default=1, help="Number of drones; they share the area.")
parser.add_argument(
    "--sensor", choices=("grid", "lidar"), default="grid", help="5 m x 5 m of vertical rays, or a lidar cone."
)
parser.add_argument(
    "--map_resolution", type=float, default=0.25, help="Cell size of the map [m], best a multiple of 0.25."
)
parser.add_argument("--reducer", choices=REDUCERS, default="median", help="How the hits of a cell become one height.")
parser.add_argument("--max_time", type=float, default=None, help="Stop after this much simulated time [s].")
parser.add_argument(
    "--settle", type=float, default=1.5, help="Hover this long at the start; the drone dips after the spawn [s]."
)
parser.add_argument(
    "--physics",
    dest="physics_backend",
    choices=("isaacsim_physx", "newton_mjwarp"),
    default="isaacsim_physx",
    help="Physics engine (the drone only works with PhysX).",
)
parser.add_argument("--allow_unsupported_physics", action="store_true", help="Try Newton anyway.")
parser.add_argument("--video", dest="record_video", action="store_true", help="Record survey.mp4.")
parser.add_argument("--camera", choices=("overview", "chase"), default="overview", help="Camera of the video.")
parser.add_argument(
    "--video_fps", type=int, default=30, help="Frame rate. There are 10 frames per second of flight, so 30 is 3x."
)
parser.add_argument("--video_stride", type=int, default=1, help="Record only every N-th policy step.")
parser.add_argument("--video_size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
parser.add_argument("--show_rays", action="store_true", help="Draw the ray hits.")
parser.add_argument("--hits_every", type=int, default=5, help="Keep ray hits for hits.npy every N steps (0: none).")
parser.add_argument("--hits_stride", type=int, default=3, help="And only every N-th ray of them.")
parser.add_argument("--seed", type=int, default=0, help="Seed of the environment.")
parser.add_argument("--out", type=str, default=None, help="Run name under runs/, or a path.")
parser.add_argument("--no_plots", action="store_true", help="Skip the figures.")
parser.add_argument("--print_config", action="store_true", help="Print the resolved setup and exit.")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import math
import time
from datetime import datetime

import numpy as np
import torch

import drone_lab.tasks  # noqa: F401  (registers the tasks)
from drone_lab.mapping import ElevationMapper, GridSpec
from drone_lab.paths import read_waypoint_rows, resolve_pattern
from drone_lab.survey_io import (
    TrajectoryRecorder,
    columns,
    finish_run,
    hit_rows,
    quat_xyzw_to_euler,
    resolve_run_dir,
)
from drone_lab.video import capture_frame, find_kit_visualizer, open_mp4_writer, playback_speedup

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import TerrainGeneratorCfg

    from drone_lab.tasks.survey.config.arl_robot_1.survey_env_cfg import SurveyEnvCfg

UNSUPPORTED_PHYSICS_MSG = (
    "--physics {name} is not supported for this robot: Isaac Lab's Multirotor applies the rotor forces through PhysX "
    "and has no Newton version. Use --physics isaacsim_physx, or pass --allow_unsupported_physics to try anyway."
)


def log(message: str) -> None:
    print(f"[survey_map] {message}", flush=True)


def configure_env(env_cfg: SurveyEnvCfg) -> None:
    """Put the command-line options into the task config."""
    env_cfg.seed = args_cli.seed
    configure_survey(env_cfg.commands.survey_target)
    configure_sensor(env_cfg.scene.mapping_scanner)
    if args_cli.record_video:
        configure_video(env_cfg)


def configure_survey(cmd) -> None:
    try:
        pattern = resolve_pattern(args_cli.pattern, bool(args_cli.waypoints), default=None)
    except ValueError as exc:
        sys.exit(f"[survey_map] {exc}")
    if pattern is not None:
        cmd.pattern = pattern
    for name in ("spacing", "altitude", "speed", "turn", "direction"):
        value = getattr(args_cli, name)
        if value is not None:
            setattr(cmd, name, value)
    if args_cli.max_lead is not None:
        cmd.max_lead = args_cli.max_lead
        cmd.slow_lead = min(cmd.slow_lead, 0.7 * args_cli.max_lead)
    if args_cli.waypoints:
        cmd.waypoints = read_waypoint_rows(args_cli.waypoints)
    if cmd.pattern == "waypoints" and not cmd.waypoints:  # the pattern can also come from a key=value argument
        sys.exit("[survey_map] --pattern waypoints needs --waypoints <file.csv|file.json>")


def configure_sensor(scanner) -> None:
    if args_cli.sensor == "lidar":
        from isaaclab.sensors import patterns

        # a cone that looks down: 16 beams from almost straight down to 50 deg below the horizon, 1152 rays
        scanner.pattern_cfg = patterns.LidarPatternCfg(
            channels=16, vertical_fov_range=(-88.0, -50.0), horizontal_fov_range=(-180.0, 180.0), horizontal_res=5.0
        )
    if args_cli.show_rays:
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkersCfg

        scanner.debug_vis = True
        scanner.visualizer_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/MappingRays",
            markers={
                "hit": sim_utils.SphereCfg(
                    radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.1))
                )
            },
        )


def configure_video(env_cfg: SurveyEnvCfg) -> None:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    from drone_lab.tasks.survey.config.arl_robot_1.survey_env_cfg import overview_camera

    open_window = "kit" in (args_cli.visualizer or [])
    width, height = args_cli.video_size
    if args_cli.camera == "chase":
        camera = dict(
            origin_type="asset",
            origin_track_path="robot",
            origin_env_index=0,
            eye=(-6.0, -8.0, 5.0),
            lookat=(0.0, 0.0, -1.0),
        )
    else:
        eye, lookat = overview_camera(env_cfg.scene.terrain.terrain_generator)
        camera = dict(eye=eye, lookat=lookat)
    env_cfg.sim.visualizer_cfgs = [
        KitVisualizerCfg(headless=not open_window, window_width=width, window_height=height, **camera)
    ]
    # not the launcher's own --video, which needs moviepy
    args_cli.enable_cameras = True
    if not open_window:
        args_cli.headless = True  # a Kit visualizer would open a window otherwise


def print_config(env_cfg: SurveyEnvCfg) -> None:
    cmd, scanner = env_cfg.commands.survey_target, env_cfg.scene.mapping_scanner
    log(
        f"task {args_cli.task}: {env_cfg.scene.num_envs} env(s), physics "
        f"{type(env_cfg.sim.physics).__name__}, dt {env_cfg.sim.dt} x decimation {env_cfg.decimation}"
    )
    log(
        f"survey: {cmd.pattern}, spacing {cmd.spacing} m, clearance {cmd.altitude} m, "
        f"speed {cmd.speed} m/s, max lead {cmd.max_lead} m, turn {cmd.turn}, waypoints {cmd.waypoints}, "
        f"settle {args_cli.settle:g} s"
    )
    log(f"mapping sensor: {type(scanner.pattern_cfg).__name__}, alignment {scanner.ray_alignment}")
    terms = [name for name, term in vars(env_cfg.observations.policy).items() if hasattr(term, "func")]
    log(f"policy observation terms: {terms}")
    visualizers = [type(v).__name__ for v in env_cfg.sim.visualizer_cfgs]
    log(f"video: {args_cli.record_video} ({args_cli.camera}), visualizers {visualizers}")


def load_policy(checkpoint: str, env: ManagerBasedRLEnv, device: str) -> tuple[torch.nn.Module, str]:
    """``(policy, kind)`` from an exported policy ("torchscript") or a training checkpoint ("rsl_rl")."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        policy = torch.jit.load(str(path), map_location=device)
        policy.eval()
        return policy, "torchscript"
    except RuntimeError:  # not an exported policy, so a training checkpoint
        pass
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    agent_cfg.device = device
    runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions), agent_cfg)
    runner.load(str(path), map_location=device)
    runner.alg.eval_mode()
    policy = runner.alg.get_policy().as_jit().to(device)
    policy.eval()
    return policy, "rsl_rl"


class Video:
    """``survey.mp4``. A problem with the video only prints a warning, so that it does not cost the flight."""

    def __init__(self, sim, path: Path, step_dt: float, start_s: float):
        self.sim = sim
        self.viz = find_kit_visualizer(sim)
        self.stride = max(1, args_cli.video_stride)
        self.writer = None
        if self.viz is None:
            log("WARNING: no Kit visualizer is active; no video will be recorded.")
            return
        self.writer = open_mp4_writer(path, args_cli.video_fps)
        speedup = playback_speedup(args_cli.video_fps, step_dt, self.stride)
        log(
            f"video: one frame per {step_dt * self.stride:.2f} s of flight at {args_cli.video_fps} fps = "
            f"{speedup:g}x real time, from the carrot start (t={start_s:g} s)"
        )

    def capture(self, step: int) -> None:
        """Record every ``stride``-th step, counted from the start of the carrot."""
        if self.writer is None or step < 0 or step % self.stride != 0:
            return
        try:
            frame = capture_frame(self.sim, self.viz)
            if frame is not None and frame.any():
                self.writer.append_data(frame)
        except Exception as exc:
            log(f"WARNING: video capture failed ({exc}); continuing without video.")
            self.writer.close()
            self.writer = None

    def close(self) -> None:
        if self.writer is None:
            return
        try:
            self.writer.close()
        except Exception as exc:
            log(f"WARNING: closing the video failed ({exc})")


class Flight:
    """What a flight leaves behind, also when it is stopped in the middle."""

    def __init__(self, mapper: ElevationMapper, settle_steps: int, max_time: float, num_envs: int, device: str):
        self.mapper = mapper
        self.recorder = TrajectoryRecorder()
        self.hits: list[np.ndarray] = []  # rows for hits.npy
        self.settle_steps = settle_steps
        self.max_time = max_time  # [s]
        self.sim_time = 0.0  # [s]
        self.start = 0.0  # wall clock [s]
        self.wall_time = 0.0  # [s]
        self.finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.crashed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.time_limit_reached = False
        self.interrupted: str | None = None  # why it was stopped
        self.error: BaseException | None = None  # to raise again once everything is saved


def fly(base: ManagerBasedRLEnv, policy, ray_spacing: float, run_dir: Path) -> Flight:
    """Fly the survey. Ctrl+C and errors end up in the result, so that the flight can be saved first."""
    term = base.command_manager.get_term("survey_target")
    settle_steps = max(0, round(args_cli.settle / base.step_dt))
    settle_s = settle_steps * base.step_dt
    # the policy does not get much faster than 1.3 m/s, whatever the carrot does, so plan with 1 m/s at most
    path_length = float(term.path_length.max())
    default_time = 3.0 * path_length / min(max(term.cfg.speed, 1e-3), 1.0) + 60.0 + settle_s
    mapper = ElevationMapper(GridSpec.for_survey(term.area, args_cli.map_resolution, ray_spacing))
    flight = Flight(mapper, settle_steps, args_cli.max_time or default_time, base.num_envs, base.device)
    video = None
    if args_cli.record_video:
        video = Video(base.sim, run_dir / "survey.mp4", base.step_dt, settle_s)
    if settle_steps:
        log(f"hovering {settle_s:g} s at the path start before the carrot starts (--settle)")

    obs, _ = base.reset()
    flight.start = time.time()
    try:
        with torch.inference_mode():
            flight_loop(base, policy, obs, flight, video)
    except KeyboardInterrupt as exc:
        flight.error, flight.interrupted = exc, "stopped with Ctrl+C"
        print()
        log(f"Ctrl+C at t={flight.sim_time:.1f} s: saving the partial run (press Ctrl+C again to abort)")
    except Exception as exc:
        flight.error, flight.interrupted = exc, f"flight loop error: {type(exc).__name__}: {exc}"
        log(
            f"ERROR at t={flight.sim_time:.1f} s ({type(exc).__name__}: {exc}); saving "
            "the partial run first, the traceback follows at the end"
        )
    if video is not None:
        video.close()
    flight.wall_time = time.time() - flight.start

    how = "finished"
    if flight.interrupted:
        how = "stopped"
    elif flight.time_limit_reached:
        how = f"stopped at the time limit ({flight.max_time:g} s, --max_time)"
    log(
        f"flight {how} after {flight.sim_time:.1f} s sim time ({flight.wall_time:.0f} s wall, "
        f"{flight.sim_time / max(flight.wall_time, 1e-9):.1f}x real time); "
        f"finished {flight.finished.tolist()}, crashed {flight.crashed.tolist()}"
    )
    return flight


def flight_loop(base: ManagerBasedRLEnv, policy, obs: dict, flight: Flight, video: Video | None) -> None:
    """Fly until every drone has reached the end of its path or crashed, or until the time is up."""
    term = base.command_manager.get_term("survey_target")
    robot = base.scene["robot"]
    commanded_speed = term.cfg.speed
    path_end = term.path_points[torch.arange(base.num_envs, device=base.device), -1]
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    try:
        for step in range(math.ceil(flight.max_time / base.step_dt)):
            # the command term reads its speed at every step; 0 holds the carrot at the start
            term.cfg.speed = 0.0 if step < flight.settle_steps else commanded_speed
            progress = term.progress.clone()
            obs, _, terminated, truncated, _ = base.step(policy(obs["policy"]))
            flight.sim_time = (step + 1) * base.step_dt

            # step() has already reset the drones that crashed, so their new state is not part of the flight
            crashed = terminated & active
            for env in torch.nonzero(crashed).flatten().tolist():
                log(f"drone {env} crashed at t={flight.sim_time:.1f} s (progress {100 * float(progress[env]):.1f} %)")
            flight.crashed |= crashed
            active &= ~(crashed | truncated)
            if torch.any(active):
                log_step(base, flight, step, torch.nonzero(active).flatten(), obs["policy"])
            if video is not None:
                video.capture(step - flight.settle_steps)

            near_end = torch.linalg.norm(robot.data.root_pos_w.torch - path_end, dim=-1) < 0.5
            flight.finished |= active & term.done & near_end
            active &= ~flight.finished
            if step % 200 == 0:
                done = ", ".join(f"{100 * p:.0f}%" for p in term.progress.tolist())
                log(
                    f"t={flight.sim_time:7.1f} s  progress [{done}]  hits {flight.mapper.num_points:,}  "
                    f"wall {time.time() - flight.start:.0f} s"
                )
            if not torch.any(active):
                return
        flight.time_limit_reached = True
    finally:
        term.cfg.speed = commanded_speed


def log_step(base: ManagerBasedRLEnv, flight: Flight, step: int, ids: torch.Tensor, obs: torch.Tensor) -> None:
    """Log the state and the ray hits of the drones ``ids``."""
    term = base.command_manager.get_term("survey_target")
    robot, scanner = base.scene["robot"], base.scene.sensors["mapping_scanner"]

    def rows(values: torch.Tensor) -> np.ndarray:
        return values[ids].cpu().numpy()

    position, carrot = rows(robot.data.root_pos_w.torch), rows(term.carrot_w)
    quat, velocity = rows(robot.data.root_quat_w.torch), rows(robot.data.root_lin_vel_w.torch)
    roll, pitch, yaw = quat_xyzw_to_euler(quat)
    env_ids = ids.cpu().numpy()
    flight.recorder.record(
        step=step,
        time=flight.sim_time,
        env=env_ids,
        **columns("x y z", position),
        **columns("qx qy qz qw", quat),
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        **columns("vx vy vz", velocity),
        **columns("wx wy wz", rows(robot.data.root_ang_vel_b.torch)),
        speed=np.linalg.norm(velocity, axis=1),
        **columns("carrot_x carrot_y carrot_z", carrot),
        carrot_dist=np.linalg.norm(position - carrot, axis=1),
        path_s=rows(term.s),
        progress=rows(term.progress),
        path_index=rows(term.segment_index),
        **columns("obs_dx obs_dy obs_dz", rows(obs)[:, :3]),
        gate=rows(term.gate),
    )
    hits = rows(scanner.data.ray_hits_w.torch).reshape(-1, 3)
    flight.mapper.add(hits)
    if args_cli.hits_every > 0 and step % args_cli.hits_every == 0:
        flight.hits.append(hit_rows(flight.sim_time, env_ids, hits, max(1, args_cli.hits_stride)))


def terrain_mesh(prim_path: str, generator_cfg: TerrainGeneratorCfg) -> tuple[tuple[np.ndarray, np.ndarray], str]:
    """The terrain as ``(vertices, faces)``, and where it comes from: the USD stage or, failing that, the generator."""
    from drone_lab.tasks.survey.mdp import terrain_mesh_from_stage

    try:
        mesh = terrain_mesh_from_stage(prim_path)
    except Exception as exc:  # the stage can be gone after an error in the simulator
        log(f"WARNING: could not read the terrain from the stage ({exc})")
        mesh = None
    if mesh is not None:
        return mesh, "usd_stage"
    from drone_lab.terrain import generate_terrain_mesh

    return generate_terrain_mesh(generator_cfg), "terrain_generator"


def save_flight(
    run_dir: Path, flight: Flight, base: ManagerBasedRLEnv, env_cfg: SurveyEnvCfg, policy_kind: str, ray_spacing: float
) -> None:
    """Make the map and write the run folder."""
    import isaaclab

    cmd = env_cfg.commands.survey_target
    term = base.command_manager.get_term("survey_target")
    mesh, mesh_source = terrain_mesh(term.cfg.terrain_prim_path, env_cfg.scene.terrain.terrain_generator)
    mapping = {
        "map_reducer": args_cli.reducer,
        "sensor": args_cli.sensor,
        "num_rays": int(base.scene.sensors["mapping_scanner"].num_rays),
        "ground_truth_source": mesh_source,
    }
    extra = {
        "source": "isaac_sim",
        "task": args_cli.task,
        "checkpoint": str(Path(args_cli.checkpoint).expanduser().resolve()),
        "policy_kind": policy_kind,
        "physics": args_cli.physics_backend,
        "pattern": cmd.pattern,
        "lawnmower_spacing_m": cmd.spacing,
        "altitude_clearance_m": cmd.altitude,
        "terrain_z_min_m": term.terrain_z_min,
        "terrain_z_max_m": term.terrain_z_max,
        "flight_z_m": term.flight_altitude,
        "max_lead_m": cmd.max_lead,
        **mapping,
        "step_dt_s": base.step_dt,
        "settle_s": flight.settle_steps * base.step_dt,
        "sim_time_s": flight.sim_time,
        "wall_time_s": flight.wall_time,
        "real_time_factor": flight.sim_time / max(flight.wall_time, 1e-9),
        "max_time_s": flight.max_time,
        "time_limit_reached": flight.time_limit_reached,
        "finished": flight.finished.tolist(),
        "interrupted": flight.interrupted,
        "isaaclab_version": getattr(isaaclab, "__version__", "unknown"),
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    if args_cli.record_video:
        extra["video_fps"] = args_cli.video_fps
        extra["video_speedup"] = playback_speedup(args_cli.video_fps, base.step_dt, args_cli.video_stride)
    finish_run(
        run_dir,
        recorder=flight.recorder,
        planned=term.waypoints,
        area=term.area,
        mapper=flight.mapper,
        reducer=args_cli.reducer,
        hits=flight.hits,
        mesh=mesh,
        commanded_speed=float(term.cfg.speed),
        crashed=flight.crashed.tolist(),
        meta={
            "source": "isaac_sim",
            **mapping,
            "grid_alignment": f"cell edges midway between ray rows (GridSpec.for_survey, ray spacing {ray_spacing} m)",
        },
        extra=extra,
    )


def plot_flight(run_dir: Path) -> None:
    try:
        from drone_lab.plotting import make_all_plots

        for path in make_all_plots(run_dir):
            log(f"wrote {path}")
    except Exception as exc:  # the run is saved, and the figures can be made again
        log(f"plotting failed ({exc}); run: python scripts/plot_survey.py {run_dir}")


def main() -> None:
    import gymnasium as gym

    from isaaclab_tasks.utils import parse_env_cfg

    if args_cli.physics_backend == "isaacsim_physx":
        hydra_overrides.append("physics=isaacsim_physx")  # the task's own PhysX settings
    elif args_cli.allow_unsupported_physics:
        args_cli.physics = args_cli.physics_backend  # the launcher then replaces every physics config
    else:
        sys.exit("[survey_map] " + UNSUPPORTED_PHYSICS_MSG.format(name=args_cli.physics_backend))
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=hydra_overrides
    )
    configure_env(env_cfg)
    if args_cli.print_config:
        print_config(env_cfg)
        return

    run_dir = resolve_run_dir(args_cli.out, env_cfg.commands.survey_target.pattern)
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"run directory: {run_dir}")
    # leaving this block shuts Isaac Sim down and ends the process, also through an exception: all work is done inside
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        base = env.unwrapped
        policy, policy_kind = load_policy(args_cli.checkpoint, base, base.device)
        log(f"policy: {args_cli.checkpoint} ({policy_kind})")
        print(base.command_manager.get_term("survey_target"))

        ray_spacing = getattr(env_cfg.scene.mapping_scanner.pattern_cfg, "resolution", 0.25)  # the lidar has none
        flight = fly(base, policy, ray_spacing, run_dir)
        saved = len(flight.recorder) > 0
        if saved:
            save_flight(run_dir, flight, base, env_cfg, policy_kind, ray_spacing)
            print((run_dir / "summary.txt").read_text())
        else:
            log("nothing was logged; no run files written")
        try:
            env.close()
        except Exception as exc:
            log(f"WARNING: env.close() failed ({exc})")
        if saved:
            if not args_cli.no_plots:
                plot_flight(run_dir)
            log(f"{'partial run saved' if flight.interrupted else 'done'}: {run_dir}")
        if flight.error is not None:
            raise flight.error  # for the exit status: 1 after an error, 130 after Ctrl+C


if __name__ == "__main__":
    main()
