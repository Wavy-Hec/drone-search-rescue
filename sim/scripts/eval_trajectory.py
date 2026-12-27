"""Fly one fixed reference with a trajectory-tracking policy and compare the flight with it.

    python scripts/eval_trajectory.py --checkpoint model_1999.pt --shape figure8 --size 2 --speed 1

Writes trajectory_eval.csv, eval_summary.json, trajectory_tracking.png and, with --video, trajectory.mp4 to runs/<out>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from isaaclab.app import add_launcher_args, launch_simulation

from drone_lab.reference import SHAPES

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True, help="TorchScript policy or RSL-RL checkpoint.")
parser.add_argument("--task", type=str, default="DroneLab-TrackTrajectory-ARL-Robot-1-v0")
parser.add_argument("--shape", choices=SHAPES, default="figure8")
parser.add_argument("--size", type=float, default=2.0, help="Radius or half-width [m].")
parser.add_argument("--speed", type=float, default=1.0, help="Peak reference speed [m/s].")
parser.add_argument("--z_amp", type=float, default=0.0, help="Amplitude of the vertical wave [m].")
parser.add_argument("--duration", type=float, default=30.0, help="Flight time [s].")
parser.add_argument("--video", dest="record_video", action="store_true", help="Record trajectory.mp4 (chase camera).")
parser.add_argument("--video_fps", type=int, default=30, help="Playback rate. One second of flight has 10 frames.")
parser.add_argument("--out", type=str, default=None, help="Run name under runs/, or a path.")
parser.add_argument("--print_config", action="store_true", help="Print the settings and exit without a simulator.")
add_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()

import csv
import json
import math

import numpy as np
import torch

import drone_lab.tasks  # noqa: F401
from drone_lab.policy import load_policy
from drone_lab.survey_io import resolve_run_dir
from drone_lab.video import VideoRecorder

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CSV_HEADER = ["t", "x", "y", "z", "ref_x", "ref_y", "ref_z", "vx", "vy", "vz", "ref_vx", "ref_vy", "ref_vz"]


def log(message: str) -> None:
    print(f"[eval_trajectory] {message}")


def configure_env():
    """The task with one drone, the chosen reference, no noise and no early end."""
    from isaaclab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=1, overrides=[*hydra_overrides, "physics=isaacsim_physx"]
    )
    reference = env_cfg.commands.reference
    reference.fixed_shape = args_cli.shape
    reference.fixed_size = args_cli.size
    reference.fixed_speed = args_cli.speed
    reference.fixed_z_amp = args_cli.z_amp
    env_cfg.events.reset_base.params.update(position_noise=0.0, attitude_noise=0.0, velocity_noise=0.0)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.episode_length_s = args_cli.duration + 5.0
    env_cfg.terminations.too_far.params["max_distance"] = 5.0
    if args_cli.record_video:
        from isaaclab_visualizers.kit import KitVisualizerCfg

        open_window = "kit" in (args_cli.visualizer or [])
        env_cfg.sim.visualizer_cfgs = [
            KitVisualizerCfg(
                headless=not open_window,
                origin_type="asset",
                origin_track_path="robot",
                eye=(-4.0, -5.0, 3.0),
                lookat=(0.0, 0.0, 0.0),
            )
        ]
        args_cli.enable_cameras = True
        if not open_window:
            args_cli.headless = True
    return env_cfg


def fly(
    env: ManagerBasedRLEnv, policy: torch.nn.Module, video: VideoRecorder | None
) -> tuple[np.ndarray, float | None]:
    """The flight, one row of ``CSV_HEADER`` per policy step, and when it ended early [s]."""
    reference = env.command_manager.get_term("reference")
    robot = env.scene["robot"]
    rows, terminated_at = [], None
    obs, _ = env.reset()
    with torch.inference_mode():
        for k in range(math.ceil(args_cli.duration / env.step_dt)):
            obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]))
            if bool(terminated[0] | truncated[0]):
                terminated_at = (k + 1) * env.step_dt
                break
            state = (
                robot.data.root_pos_w.torch,
                reference.ref_pos_w,
                robot.data.root_lin_vel_w.torch,
                reference.ref_vel_w,
            )
            rows.append([float(reference.t[0]), *torch.cat([v[0] for v in state]).tolist()])
            if video is not None:
                video.add_frame()
    return np.asarray(rows, dtype=np.float64), terminated_at


def save_results(run_dir: Path, data: np.ndarray, terminated_at: float | None, policy_kind: str) -> None:
    """Write the table, the summary and the figure."""
    from drone_lab.plotting import plot_trajectory_tracking

    with open(run_dir / "trajectory_eval.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows([[f"{v:.5f}" for v in row] for row in data])
    pos, ref_pos, vel, ref_vel = data[:, 1:4], data[:, 4:7], data[:, 7:10], data[:, 10:13]
    err = np.linalg.norm(pos - ref_pos, axis=1)
    err_xy = np.linalg.norm(pos[:, :2] - ref_pos[:, :2], axis=1)
    err_vel = np.linalg.norm(vel - ref_vel, axis=1)
    summary = {
        "task": args_cli.task,
        "checkpoint": args_cli.checkpoint,
        "policy_kind": policy_kind,
        "shape": args_cli.shape,
        "size_m": args_cli.size,
        "speed_mps": args_cli.speed,
        "z_amp_m": args_cli.z_amp,
        "duration_s": float(data[-1, 0]),
        "terminated_at_s": terminated_at,
        "position_rmse_m": float(np.sqrt(np.mean(err**2))),
        "position_max_m": float(err.max()),
        "horizontal_rmse_m": float(np.sqrt(np.mean(err_xy**2))),
        "velocity_rmse_mps": float(np.sqrt(np.mean(err_vel**2))),
    }
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    png = plot_trajectory_tracking(
        data[:, 0],
        pos,
        ref_pos,
        run_dir / "trajectory_tracking.png",
        title=f"Trajectory tracking: {args_cli.shape}, {args_cli.size:g} m, {args_cli.speed:g} m/s",
    )
    print(json.dumps(summary, indent=2))
    log(f"wrote {png}")


def main() -> None:
    import gymnasium as gym

    env_cfg = configure_env()
    if args_cli.print_config:
        reference = env_cfg.commands.reference
        log(
            f"{args_cli.task}: reference {reference.fixed_shape}, size {reference.fixed_size} m, "
            f"speed {reference.fixed_speed} m/s, z_amp {reference.fixed_z_amp} m, {args_cli.duration} s, physics "
            f"{type(env_cfg.sim.physics).__name__}"
        )
        return
    run_dir = resolve_run_dir(args_cli.out, f"track_{args_cli.shape}")
    run_dir.mkdir(parents=True, exist_ok=True)

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        policy, policy_kind = load_policy(args_cli.checkpoint, env, env.device, args_cli.task)
        video = None
        if args_cli.record_video:
            video = VideoRecorder(env.sim, run_dir / "trajectory.mp4", args_cli.video_fps, env.step_dt)
        data, terminated_at = fly(env, policy, video)
        if video is not None:
            video.close()
        env.close()
        # still inside launch_simulation, because leaving it ends the process
        if len(data) == 0:
            log(f"the episode ended immediately (terminated at {terminated_at} s); nothing to plot")
        else:
            save_results(run_dir, data, terminated_at, policy_kind)


if __name__ == "__main__":
    main()
