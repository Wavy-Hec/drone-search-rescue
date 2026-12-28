#!/usr/bin/env python3
"""Let the custom quadruped explore damaged buildings on its own.

    python indoor/scripts/isaac_explore.py --floors 202 --out runs/explore --video
    python indoor/scripts/isaac_explore.py --floors 200-231 --out runs/explore

Every robot is on a floor of its own and has its own pilot, the C++ program of ``explorer/``. The pilot gets what the
robot could measure itself: the laser on its back and its odometry. It draws the map, finds the robot on it, and says
how fast to walk and to turn. The walking policy of ``quadruped/`` turns that into steps. A robot does not know where in
the building it is and in which direction it looks: it starts in any, and sees everything from its start.

With ``--people`` there are people on the floors. They are boxes, and the robot has a camera and looks for them. What
the detector says about a picture comes from the simulated camera of ``explorer/``, which finds and misses people about
as often as a real one, see ``indoor/README.md``.

Prints how every robot did, also after Ctrl+C. For floor 200 it writes ``floor_200.log`` and ``floor_200.truth.tum``,
both seen from the start, see ``indoor_sar/lidar_log.py``, and the folder ``film_200`` for ``draw_exploration.py``. On
several floors that holds only the first and the last map.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src"), str(ROOT / "quadruped" / "src")]
CHECKPOINT = ROOT / "quadruped" / "checkpoints" / "rubble_policy.pt"

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--floors", default="200", help="seeds of the floors and of the sensors' noise: 202 or 200-231")
parser.add_argument("--out", type=Path, required=True, help="folder for the files")
parser.add_argument("--policy", type=Path, default=CHECKPOINT, help="walking policy (model_*.pt of the rubble task)")
parser.add_argument("--fixed-laser", action="store_true", help="fix the laser to the robot, so that it leans with it")
parser.add_argument("--people", action="store_true", help="put people on the floors, and let the robots look for them")
parser.add_argument("--minutes", type=float, default=15.0, help="stop after so long")
# The outline of the robot while it walks, legs included. With the released policy it leans to one side, and its feet
# reach up to 0.1 m farther now and then.
parser.add_argument("--front", type=float, default=0.54, help="from the middle of the robot to its front and rear [m]")
parser.add_argument("--side", type=float, default=0.36, help="and to either side [m]")
parser.add_argument("--narrow", type=float, default=0.42, help="it keeps this far from walls with its middle [m]")
parser.add_argument("--speed", type=float, default=0.5, help="[m/s]")
parser.add_argument("--sideways", type=float, default=0.2, help="of a step to the side, when it needs room [m/s]")
parser.add_argument("--video", dest="record_video", action="store_true", help="record a view from above, of one floor")
add_launcher_args(parser)
args = parser.parse_args()
first, _, last = args.floors.partition("-")
SEEDS = tuple(range(int(first), int(last or first) + 1))
if args.record_video and len(SEEDS) > 1:
    parser.error("--video needs a single floor")

import gymnasium as gym
import numpy as np
import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import PreviewSurfaceCfg
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_tasks.utils import parse_env_cfg

import quadruped_lab.tasks  # noqa: F401 (registers the tasks)
from indoor_sar.building import floor_corners
from indoor_sar.isaac.film import Film, look_down
from indoor_sar.isaac.scene import (
    BUILDING_COLOUR,
    LASER_RANGE,
    RESOLUTION,
    building_terrain,
    laser,
    people_on_floor,
    scan,
)
from indoor_sar.isaac.walking import flat_ground, mlp_policy
from indoor_sar.lidar_log import DriveLog
from indoor_sar.people import Body, count_found, write_people
from indoor_sar.pilot import Pilot, SimulatedCamera, area_seen, from_start, read_moment, to_floor
from indoor_sar.speed_control import SpeedControl
from indoor_sar.standin import make_floor, write_floor

TASK = "Isaac-Velocity-Rubble-Custom-Quad-v0"
SIZE = (24.0, 16.0)  # of a floor [m]
RAYS = 360  # of a scan
DT = 0.1  # from scan to scan [s]
PICTURE_EVERY = 2  # scans
BEHIND = 0.07  # its legs reach farther back than forwards: the middle of the outline is so far behind the trunk's [m]
PASSAGE = 1.1  # a robot has to see what lies behind passages of this width, about its own length [m]


@dataclass
class Robot:
    """One robot: what it has to do with the outside world, and how it is doing."""

    seed: int
    start: np.ndarray  # where it is set down on its floor: x, y [m] and yaw [rad]. It does not know that
    pilot: Pilot
    log: DriveLog
    film: Path
    people: list[Body]  # who is on its floor
    camera: SimulatedCamera | None
    poses: list[np.ndarray] = field(default_factory=list)  # where it was at every scan, on its floor
    off: list[float] = field(default_factory=list)  # and how far off its SLAM was [m]
    back: bool = False  # it says that nothing is left, and that it is at its start
    fell: bool = False
    given_up: int = 0  # places
    touched: float = 0.0  # how long its trunk, a hip or a thigh touched something [s]
    on_people: float = 0.0  # how long its outline was over somebody [s]


def main() -> None:
    columns = math.ceil(math.sqrt(len(SEEDS) * SIZE[1] / SIZE[0]))
    corners = floor_corners(len(SEEDS), columns, SIZE)
    middle = (np.array([columns, math.ceil(len(SEEDS) / columns)]) * SIZE) / 2  # it is the origin of the world
    policy = mlp_policy(args.policy)
    cfg = settings(columns)
    if args.record_video:
        look_down(cfg, args)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg).unwrapped
        robots = [new_robot(seed) for seed in SEEDS]
        try:
            explore(env, policy.to(env.device), robots, corners - middle)
        except KeyboardInterrupt:
            print("stopped")
        finally:
            for robot in robots:
                robot.log.__exit__()
                robot.pilot.close()
                if robot.camera:
                    robot.camera.close()
        report(robots)
        env.close()


def settings(columns: int):
    """The rubble task, but in buildings, without noise and pushes, and told from outside how fast to walk."""
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=len(SEEDS))
    cfg.seed = SEEDS[0]
    cfg.episode_length_s = 60.0 * args.minutes + 60.0
    terrain = cfg.scene.terrain
    terrain.terrain_generator = building_terrain(SEEDS, columns, SIZE, args.people)
    terrain.use_terrain_origins, terrain.max_init_terrain_level = False, None
    terrain.visual_material = PreviewSurfaceCfg(diffuse_color=BUILDING_COLOUR)
    cfg.curriculum.terrain_levels = None
    cfg.scene.laser = laser(cfg.scene.height_scanner.prim_path, directions=10 * RAYS, level=not args.fixed_laser)
    speed = cfg.commands.base_velocity  # explore() sets it
    speed.resampling_time_range, speed.debug_vis = (1e9, 1e9), False
    speed.modes = {"walk": speed.modes["walk"]}  # a robot in the mode "stand" does not do as it is told
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.height_scan.func, cfg.observations.policy.height_scan.params = flat_ground, {}
    for name in ("add_base_mass", "base_com", "base_external_force_torque", "push_robot"):
        setattr(cfg.events, name, None)
    # It may touch a door frame, which explore() counts. It has fallen when its trunk is tilted too far or too low: it
    # walks at 0.6 to 0.7 m, and lies at less than 0.35 m.
    cfg.terminations.base_contact = None
    cfg.terminations.flipped = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})
    cfg.terminations.sank = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.42})
    return cfg


def new_robot(seed: int) -> Robot:
    film = args.out / f"film_{seed}"
    film.mkdir(parents=True, exist_ok=True)
    for old in (*film.glob("*.pgm"), *film.glob("*.txt")):
        old.unlink()
    options = ["--film", str(film), "--every", "1" if len(SEEDS) == 1 else "1e9"]
    for name in ("front", "side", "narrow", "speed", "sideways"):
        options += [f"--{name}", str(getattr(args, name))]
    people, camera = [], None
    if args.people:
        options.append("--camera")
        people, plan, who = people_on_floor(seed, SIZE), args.out / f"plan_{seed}.pgm", args.out / f"people_{seed}.txt"
        write_floor(plan, make_floor(seed, SIZE, RESOLUTION)[0])
        write_people(who, people)
        camera = SimulatedCamera(plan, who, seed)
    pilot = Pilot(*options)
    name = args.out / f"floor_{seed}"
    log = DriveLog(name, RAYS, range_max=LASER_RANGE, sensor=(BEHIND, 0.0), seed=seed, reader=pilot)
    start = np.array([1.25, 1.25, np.random.default_rng(seed).uniform(-math.pi, math.pi)])
    np.savetxt(film / "start.pose", start)
    return Robot(seed, start, pilot, log, film, people, camera)


def explore(env, policy, robots: list[Robot], corners: np.ndarray) -> None:
    """Let every robot walk as its pilot says, until all are back at their starts or the time is up.

    ``corners`` are those of the floors in the world.
    """
    data, command = env.scene["robot"].data, env.command_manager.get_term("base_velocity")
    upper_body = SceneEntityCfg("contact_forces", body_names=["trunk", ".*_hip", ".*_thigh"])
    upper_body.resolve(env.scene)
    control = SpeedControl(len(robots), DT)
    wanted, measured = np.zeros((len(robots), 3)), np.zeros((len(robots), 3))
    every = round(DT / env.step_dt)
    along, across = np.linspace(-args.front, args.front, 7), np.linspace(-args.side, args.side, 5)
    body = np.stack(np.meshgrid(along, across), axis=-1).reshape(-1, 2)  # points all over the robot
    film = Film(env, f"{args.out}/floor_{SEEDS[0]}.mp4") if args.record_video else None
    obs, _ = env.reset()
    set_down(env, robots, corners)
    with torch.inference_mode():
        for step in range(round(60.0 * args.minutes / env.step_dt)):
            walking = [i for i, robot in enumerate(robots) if not robot.back and not robot.fell]
            if not walking:
                return
            if step % every == 0:
                yaw = data.heading_w.torch.cpu().numpy().astype(float)
                ahead = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
                xy = data.root_pos_w.torch[:, :2].cpu().numpy() - BEHIND * ahead - corners
                ranges = scan(env, RAYS).cpu().numpy().astype(float)
                for i in walking:
                    robot, here = robots[i], np.append(xy[i], yaw[i])
                    if robot.camera and step % (PICTURE_EVERY * every) == 0:
                        robot.log.picture(robot.camera.look(here))
                    own = np.append(from_start(robot.start, xy[i]), yaw[i] - robot.start[2])
                    robot.log.add(step * env.step_dt, own, ranges[i])
                    robot.on_people += DT * any((p.away(to_floor(here, body)) < 0.0).any() for p in robot.people)
                wanted[:] = 0.0
                for i in walking:
                    robot, answer = robots[i], robots[i].pilot.answer()
                    wanted[i], measured[i] = answer.speed, robot.log.speed
                    robot.back, robot.given_up = answer.finished, answer.given_up
                    robot.poses.append(np.append(xy[i], yaw[i]))
                    robot.off.append(math.dist(to_floor(robot.start, answer.pose[:2]), xy[i]))
                command.vel_command_b[:] = torch.as_tensor(control(wanted, measured), dtype=torch.float32)
            if film and step % 2 == 0:
                film.shoot()
            obs, _, fell, _, _ = env.step(policy(obs["policy"]))
            fell, touching = fell.tolist(), mdp.illegal_contact(env, 1.0, upper_body).tolist()
            for i in walking:
                robots[i].fell = fell[i]
                robots[i].touched += env.step_dt * touching[i]
            if (step + 1) % round(60.0 / env.step_dt) == 0:
                minutes, back = (step + 1) * env.step_dt / 60, sum(robot.back for robot in robots)
                print(f"after {minutes:.0f} min: {back} of {len(robots)} are back", flush=True)


def set_down(env, robots: list[Robot], corners: np.ndarray) -> None:
    """Put every robot at its start, at rest."""
    robot, n = env.scene["robot"], len(robots)
    starts = np.stack([r.start for r in robots])
    xy = corners + starts[:, :2] + BEHIND * np.stack([np.cos(starts[:, 2]), np.sin(starts[:, 2])], axis=1)
    x_y, yaw = (torch.as_tensor(v, dtype=torch.float32, device=env.device) for v in (xy, starts[:, 2]))
    zero, everyone = torch.zeros(n, device=env.device), torch.arange(n, device=env.device)
    pose = [x_y, robot.data.default_root_pose.torch[:, 2:3], quat_from_euler_xyz(zero, zero, yaw)]
    robot.write_root_pose_to_sim_index(root_pose=torch.cat(pose, dim=1), env_ids=everyone)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=everyone)
    env.sim.forward()


def report(robots: list[Robot]) -> None:
    print("\nfloor  end       minutes  metres  has seen         given up  touched  SLAM off (average, most)", end="")
    print("  people  maybe  others  over somebody" if args.people else "")
    done = 0
    for robot in robots:
        if not robot.poses:
            continue
        occupied, _ = make_floor(robot.seed, SIZE, RESOLUTION)
        for body in robot.people:  # it cannot climb over them, and somebody may lie in a doorway
            x, y = (body.points(RESOLUTION / 2) / RESOLUTION).astype(int).T
            occupied[y, x] = True
        seen, whole = area_seen(robot.film, occupied, RESOLUTION, PASSAGE / 2)
        done += robot.back and seen > 0.99 * whole
        way = np.array(robot.poses)[:: round(1.0 / DT), :2]  # one pose a second, not to count how it sways
        metres = np.hypot(*np.diff(way, axis=0).T).sum()
        off = np.array(robot.off)
        print(
            f"{robot.seed:5d}  {'FELL' if robot.fell else 'back' if robot.back else 'not back':8s}"
            f"  {len(robot.poses) * DT / 60:7.1f}  {metres:6.0f}  {seen:4.0f} of {whole:4.0f} m2  {robot.given_up:8d}"
            f"  {robot.touched:5.1f} s  {100 * math.sqrt((off**2).mean()):7.1f} cm {100 * off.max():5.1f} cm",
            end="",
        )
        if args.people:
            marks = read_moment(max(robot.film.glob("*.txt")))[1]
            places, maybe = marks.get("person", []), len(marks.get("maybe", []))
            found = count_found(to_floor(robot.start, np.concatenate(places or [np.zeros((0, 2))])), robot.people)
            others = len(places) - found
            print(f"  {found:6d} of {len(robot.people)}  {maybe:5d}  {others:6d}  {robot.on_people:11.1f} s", end="")
        print()
    print(f"{done} of {len(robots)} robots saw everything they could get to and came back", end=", ")
    print(f"{sum(robot.fell for robot in robots)} fell", flush=True)


if __name__ == "__main__":
    main()
