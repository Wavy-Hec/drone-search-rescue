#!/usr/bin/env python3
"""Walk the custom quadruped through a damaged building with a laser on its back, and record the drive for the SLAM.

The building is a floor of the 2-D stand-in (``make_lidar_log.py --seed`` the same), and the robot walks the way the
frontier exploration takes through it. In Isaac Sim, in the environment ``env_isaaclab``:

    python indoor/scripts/isaac_slam.py --seed 200 --out runs/isaac --video

Writes ``floor_200.log`` and ``floor_200.truth.tum`` (``indoor_sar/lidar_log.py``) and with ``--video`` a view from
above, ``floor_200.mp4``. Then run the SLAM on it:

    indoor/lidar_slam/build/run_log runs/isaac/floor_200.log --trajectory runs/isaac/slam.tum
    python indoor/scripts/evaluate_trajectory.py runs/isaac/floor_200.truth.tum runs/isaac/slam.tum

Live over ROS 2 the simulator needs no ROS: make ``floor_200.log`` a named pipe before the start, and let ``play_log``
read it in a ROS 2 terminal (``indoor/README.md``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src"), str(ROOT / "quadruped" / "src")]
CHECKPOINT = ROOT / "quadruped" / "checkpoints" / "rubble_policy.pt"

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--seed", type=int, default=200, help="the floor, and the noise of the sensors")
parser.add_argument("--out", type=Path, required=True, help="folder for the files")
parser.add_argument("--policy", type=Path, default=CHECKPOINT, help="walking policy (model_*.pt of the rubble task)")
parser.add_argument("--fixed-laser", action="store_true", help="fix the laser to the robot, so that it leans with it")
parser.add_argument("--range-noise", type=float, default=0.015, help="of the laser, standard deviation [m]")
parser.add_argument("--range-noise-share", type=float, default=0.0, help="and this share of the range on top")
parser.add_argument("--drift", type=float, default=1.0, help="scale of the odometry's drift; 0: none")
parser.add_argument("--video", dest="record_video", action="store_true", help="record a view from above")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import quadruped_lab.tasks  # noqa: E402, F401  (registers the tasks)
import torch  # noqa: E402
from isaaclab.sim import PreviewSurfaceCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from drone_lab.tasks.rescue.rescue_env_cfg import apply_rescue_task  # noqa: E402
from indoor_sar.frontier import FrontierCfg  # noqa: E402
from indoor_sar.isaac.scene import LASER_RANGE, RESOLUTION, building_terrain, laser, scan  # noqa: E402
from indoor_sar.isaac.walking import flat_ground, mlp_policy  # noqa: E402
from indoor_sar.lidar_log import DriveLog  # noqa: E402
from indoor_sar.standin import exploration_path, legs, make_floor  # noqa: E402

TASK = "Isaac-Velocity-Rubble-Custom-Quad-v0"
CLEARANCE = 0.55  # the way keeps this far from walls: the robot is 0.9 m long, and doors are 1.2 m wide [m]
ROOM = 1.2  # and this far where it can: the robot needs room to turn [m]
SPEED, LOOKAHEAD = 0.5, 0.5  # [m/s], [m]: short, so that it does not cut corners
STUCK_AFTER = 20.0  # [s] without progress
RAYS = 360  # of a scan


def main() -> None:
    occupied, start = make_floor(args.seed, resolution=RESOLUTION)
    corner = -0.5 * RESOLUTION * np.array(occupied.shape[::-1])  # of the floor, whose middle is the world's origin
    path = exploration_path(occupied, start, RESOLUTION, FrontierCfg(robot_radius_m=CLEARANCE), room_m=ROOM)
    ways = legs(path + corner)
    if not ways:
        sys.exit(f"floor {args.seed}: rubble closes off the first room, take another --seed")
    policy = mlp_policy(args.policy)
    length = float(np.hypot(*np.diff(path, axis=0).T).sum())

    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    apply_rescue_task(cfg, terrain_generator=building_terrain((args.seed,)), episode_length_s=60.0 + 4.0 * length)
    cfg.scene.terrain.visual_material = PreviewSurfaceCfg(diffuse_color=(0.62, 0.6, 0.56))
    cfg.scene.laser = laser(cfg.scene.height_scanner.prim_path, directions=10 * RAYS, level=not args.fixed_laser)
    cfg.observations.policy.height_scan.func, cfg.observations.policy.height_scan.params = flat_ground, {}
    cfg.terminations.base_contact = None  # it may brush a door frame when it turns; a fall is a tilt of the trunk
    route = cfg.commands.base_velocity
    route.path_xy, route.cruise_speed, route.lookahead_m = ways[0].round(4).tolist(), SPEED, LOOKAHEAD
    cfg.seed = args.seed
    if args.record_video:
        from isaaclab_visualizers.kit import KitVisualizerCfg

        window = "kit" in (args.visualizer or [])
        view = {"window_width": 1280, "window_height": 864, "eye": (0.0, -10.0, 21.0), "lookat": (0.0, -0.5, 0.0)}
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=not window, **view)]
        args.enable_cameras, args.headless = True, not window

    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"floor_{args.seed}"
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg).unwrapped
        problem, lean = walk(env, policy.to(env.device), name, corner, ways)
        print(f"{name}.log: {problem or 'the whole way walked'}", flush=True)
        print(f"the robot leaned {lean:.1f} degrees on average", flush=True)
        env.close()
        if problem:
            sys.exit(1)  # in here: closing Isaac Sim ends the process


def walk(env, policy, name: Path, corner: np.ndarray, ways: list[np.ndarray]) -> tuple[str, float]:
    """Walk the pieces of the way one after the other, with a scan every 0.1 s. Returns what went wrong, if anything,
    and how far the trunk leaned on average [degrees]."""
    robot = env.scene["robot"]
    route = env.command_manager.get_term("base_velocity")
    every = round(0.1 / env.step_dt)
    film = Film(env, f"{name}.mp4") if args.record_video else None
    noise = {"range_noise": args.range_noise, "range_noise_share": args.range_noise_share, "drift": args.drift}
    causes = env.termination_manager
    obs, _ = env.reset()
    lengths = [float(np.hypot(*np.diff(way, axis=0).T).sum()) for way in ways]
    piece, best, best_t, step = 0, 0.0, 0.0, 0
    leans = []
    with (
        torch.inference_mode(),
        DriveLog(name, RAYS, range_max=LASER_RANGE, sensor=(0.0, 0.0), seed=args.seed, **noise) as log,
    ):
        while True:
            t = step * env.step_dt
            if step % every == 0:
                pose = [
                    *(robot.data.root_pos_w.torch[0, :2].cpu().numpy() - corner),
                    float(robot.data.heading_w.torch[0]),
                ]
                log.add(t, np.array(pose), scan(env, RAYS)[0].cpu().numpy().astype(float))
                leans.append(np.degrees(np.arccos(np.clip(-float(robot.data.projected_gravity_b.torch[0, 2]), -1, 1))))
            if film and step % 2 == 0:
                film.shoot()
            obs, _, fell, late, _ = env.step(policy(obs["policy"]))
            step += 1
            progress = float(route.progress_s[0])
            if progress > best + 0.2:
                best, best_t = progress, t
            walked = sum(lengths[:piece]) + best
            if step % 500 == 0:
                off = float(np.hypot(*(log.odometry[:2] - pose[:2])))
                print(f"{t:6.0f} s  {walked:5.1f} of {sum(lengths):.1f} m  odometry {off:.2f} m off", flush=True)
            if bool(fell[0]):
                why = " and ".join(n for n in causes.active_terms if bool(causes.get_term(n)[0]))
                return f"it fell after {walked:.1f} m ({why})", np.mean(leans)
            if bool(late[0]):
                return f"out of time after {walked:.1f} m", np.mean(leans)
            if bool(route.goal_reached[0]):
                piece, best, best_t = piece + 1, 0.0, t
                if piece == len(ways):
                    return "", np.mean(leans)
                route.set_route(0, ways[piece])
            if t - best_t > STUCK_AFTER:
                return f"the robot is stuck after {walked:.1f} m", np.mean(leans)


class Film:
    """The Isaac Sim view as a video, in real time."""

    def __init__(self, env, path: str):
        from drone_lab.video import find_kit_visualizer, open_mp4_writer

        self.sim, self.view = env.sim, find_kit_visualizer(env.sim)
        self.writer = open_mp4_writer(path, 25)

    def shoot(self) -> None:
        from drone_lab.video import capture_frame

        frame = capture_frame(self.sim, self.view) if self.view else None
        if frame is not None and frame.any():
            self.writer.append_data(frame)


if __name__ == "__main__":
    main()
