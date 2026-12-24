# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Measure how well a policy walks: falls, tracking errors, posture and rewards over whole episodes, without video.

The env is built as ``isaaclab play`` builds it, and every env runs for ``--episodes`` episodes.

    python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 \\
        --checkpoint "$PWD/checkpoints/rubble_policy.pt" --out logs/eval/rubble.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

    from episode_recorder import EpisodeRecorder
    from stale_joint_state import StaleJointState


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    """The script's and Isaac Lab's own options, and the remaining ``physics=`` and Hydra overrides."""
    from isaaclab.app import add_launcher_args
    from isaaclab_tasks.utils import setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=2, help="episodes per env")
    parser.add_argument("--policy", choices=("checkpoint", "zero", "random"), default="checkpoint")
    parser.add_argument("--checkpoint", default=None, help="rsl-rl 5 checkpoint for --policy checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_env_cfg", action="store_true", help="use the env as in training, not as in play")
    parser.add_argument("--label", default=None, help="a name to store with the results")
    parser.add_argument("--out", default=None, help="JSON file for the summary and the single episodes")
    parser.add_argument("--max_steps", type=int, default=None, help="stop after this many steps in any case")
    parser.add_argument(
        "--native_refresh",
        choices=("off", "measure", "fix"),
        default="off",
        help="with env.sim.use_newton_actuators=true: measure how old the joint state is that the actuators read, or "
        "also refresh it",
    )
    add_launcher_args(parser)
    return setup_preset_cli(parser, sys.argv[1:])


def _settings(args: argparse.Namespace, env_cfg: ManagerBasedRLEnvCfg, overrides: list[str]) -> dict:
    """The settings that decide the result, to print and to store with it."""
    physics, robot = env_cfg.sim.physics, env_cfg.scene.robot
    return {
        "task": args.task,
        "play_mode": not args.train_env_cfg,
        "num_envs": env_cfg.scene.num_envs,
        "seed": env_cfg.seed,
        "physics_cfg": type(physics).__name__,
        # Newton has no such setting
        "enable_external_forces_every_iteration": getattr(physics, "enable_external_forces_every_iteration", None),
        "use_newton_actuators": env_cfg.sim.use_newton_actuators,
        "robot_usd": robot.spawn.usd_path,
        "init_pos": list(robot.init_state.pos),
        "episode_length_s": env_cfg.episode_length_s,
        "sim_dt": env_cfg.sim.dt,
        "decimation": env_cfg.decimation,
        "policy_corruption": env_cfg.observations.policy.enable_corruption,
        "hydra_args": overrides,
    }


def _load_policy(args: argparse.Namespace, env: RslRlVecEnvWrapper, agent_cfg: RslRlOnPolicyRunnerCfg) -> Callable:
    """The function from observations to actions that ``--policy`` asks for."""
    import torch

    from isaaclab_rl.rsl_rl import create_rsl_rl_runner

    shape = (env.num_envs, env.num_actions)
    if args.policy == "zero":  # hold the default pose
        return lambda obs: torch.zeros(shape, device=env.device)
    if args.policy == "random":
        generator = torch.Generator(device=env.device).manual_seed(args.seed)
        return lambda obs: 2.0 * torch.rand(shape, device=env.device, generator=generator) - 1.0
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(args.checkpoint, map_location=env.device)
    print(f"[EVAL] loaded {args.checkpoint} (iteration {runner.current_learning_iteration})")
    return runner.get_inference_policy(device=env.device)


def _run(
    env: RslRlVecEnvWrapper,
    policy: Callable,
    recorder: EpisodeRecorder,
    max_steps: int,
    stale_state: StaleJointState | None,
) -> int:
    """Step the env until all episodes are recorded, at most ``max_steps`` times. Returns the number of steps."""
    import torch

    step = 0
    obs = env.get_observations()
    with torch.inference_mode():
        while step < max_steps and not recorder.done:
            command = env.unwrapped.command_manager.get_command("base_velocity").clone()
            actions = policy(obs)
            if stale_state is not None:
                stale_state.substep = 0
            obs, _, dones, _ = env.step(actions)
            recorder.after_step(command, actions, dones.bool())
            step += 1
            if step % 250 == 0:
                print(f"[EVAL] step {step}: {len(recorder.records)} episodes recorded", flush=True)
    return step


def summarize(records: list[dict], reward_names: list[str], max_episode_length_s: float) -> dict:
    """Shares of all episodes, and means over all steps (so a long episode counts more than a short one).

    The rewards are episode sums divided by ``max_episode_length_s``, as in Isaac Lab's ``Episode_Reward`` logs.
    """
    n = len(records)
    if n == 0:
        return {"episodes": 0}
    steps = sum(r["alive_steps"] for r in records) or 1.0
    lengths = [r["length_s"] for r in records]
    mean_length = sum(lengths) / n

    def share(key: str) -> float:
        return sum(r[key] for r in records) / n

    def step_mean(key: str) -> float:
        return sum(r[key] * r["alive_steps"] for r in records) / steps

    rewards = {name: sum(r["reward_sum"][name] for r in records) / n / max_episode_length_s for name in reward_names}
    return {
        "episodes": n,
        "mean_episode_length_s": mean_length,
        "std_episode_length_s": math.sqrt(sum((x - mean_length) ** 2 for x in lengths) / n),
        "min_episode_length_s": min(lengths),
        "frac_base_contact": share("base_contact"),
        "frac_time_out": sum(r["time_out"] and not r["base_contact"] for r in records) / n,
        "frac_tilt_gt_60deg": share("tilt_gt_60deg"),
        "lean_deg": step_mean("lean_deg"),
        "frac_short_lt_5s": sum(x < 5.0 for x in lengths) / n,
        "lin_vel_err_mps": step_mean("lin_err"),
        "ang_vel_err_radps": step_mean("ang_err"),
        "cmd_speed_mps": step_mean("cmd_speed"),
        "speed_mps": step_mean("speed"),
        "base_height_m": step_mean("base_height"),
        "foot_contact_frac": step_mean("foot_contact_frac"),
        "calf_contact_frac": step_mean("calf_contact_frac"),
        "joint_pos_mean_deg": {
            group: sum(r["joint_pos_mean_deg"][group] * r["alive_steps"] for r in records) / steps
            for group in ("hip", "thigh", "calf")
        },
        "action_abs_mean": step_mean("action_abs_mean"),
        "frac_bc_trunk": share("bc_trunk"),
        "frac_bc_thigh": share("bc_thigh"),
        "median_min_base_height_m": sorted(r["min_base_height"] for r in records)[n // 2],
        "episode_reward_per_term": rewards,
        "episode_reward_total": sum(rewards.values()),
    }


def main() -> int:
    """Build the env, run the policy, print the summary and write it to ``--out``."""
    args, overrides = _parse_args()
    sys.argv = [sys.argv[0], *overrides]  # resolve_task_config reads them from there

    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config

    import quadruped_lab.tasks  # noqa: F401  (registers the project's tasks)
    from episode_recorder import EpisodeRecorder

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=not args.train_env_cfg)
    if args.policy == "checkpoint" and not args.checkpoint:
        raise SystemExit("--policy checkpoint needs --checkpoint")
    if args.native_refresh != "off" and not env_cfg.sim.use_newton_actuators:
        raise SystemExit("--native_refresh needs env.sim.use_newton_actuators=true")
    start = time.time()
    with launch_simulation(env_cfg, args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.seed = args.seed
        apply_env_overrides(args, env_cfg)
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        torch.manual_seed(args.seed)
        settings = _settings(args, env_cfg, overrides)
        print("[EVAL] resolved config: " + json.dumps(settings, default=str))

        stale_state = None
        if args.native_refresh != "off":
            from stale_joint_state import StaleJointState  # needs the running simulator

            stale_state = StaleJointState(args.native_refresh)

        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        try:
            recorder = EpisodeRecorder(env.unwrapped, args.episodes)
            max_steps = args.max_steps or args.episodes * int(env.unwrapped.max_episode_length) + 10
            steps = _run(env, _load_policy(args, env, agent_cfg), recorder, max_steps, stale_state)
            summary = {
                **summarize(recorder.records, recorder.reward_names, env.unwrapped.max_episode_length_s),
                "label": args.label,
                "policy": args.policy,
                "checkpoint": args.checkpoint,
                "steps": steps,
                "wall_s": round(time.time() - start, 1),
                "complete": recorder.done,
                "resolved": settings,
                "default_joint_pos_deg": recorder.default_joint_pos_deg(),
                "native_refresh": args.native_refresh,
            }
            if stale_state is not None:
                summary["native_state_staleness_per_substep"] = stale_state.summary()
            print("[EVAL] summary: " + json.dumps({k: v for k, v in summary.items() if k != "resolved"}, default=str))
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                results = {"summary": summary, "episodes": recorder.records}
                Path(args.out).write_text(json.dumps(results, indent=1, default=str))
                print(f"[EVAL] wrote {args.out}")
        finally:
            close_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
