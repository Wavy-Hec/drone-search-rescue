#!/usr/bin/env python3
"""How often does a trained navigation policy reach its goal, on 48 floors it was not trained on?

    python indoor/scripts/eval_navigation.py --checkpoint logs/rsl_rl/indoor_navigation/<run>/model_299.pt
    python indoor/scripts/eval_navigation.py --policy shortest

``--policy shortest`` knows the floor plan and walks down the shortest way at up to 0.6 m/s. It reaches about as many
goals as one can hope for; a trained policy may be faster.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "sim" / "src"), str(ROOT / "quadruped" / "src")]

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=Path, help="model_*.pt of the training")
parser.add_argument("--policy", choices=["trained", "shortest"], default="trained")
parser.add_argument("--num_envs", type=int, default=128, help="robots at the same time")
parser.add_argument("--episodes", type=int, default=4, help="goals per robot")
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
args = parser.parse_args()
if args.policy == "trained" and args.checkpoint is None:
    parser.error("--checkpoint is missing (or --policy shortest)")

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from indoor_sar.isaac.navigation import REACHED, shortest_way  # noqa: E402
from indoor_sar.isaac.walking import mlp_policy  # noqa: E402

TASK = "Indoor-Navigation-Custom-Quad-v0"


def main() -> None:
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.play_mode()
    cfg.scene.num_envs, cfg.commands.goal.debug_vis, cfg.seed = args.num_envs, bool(args.visualizer), args.seed
    policy = mlp_policy(args.checkpoint) if args.policy == "trained" else None
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg).unwrapped
        if policy:
            policy.to(env.device)
        ends = env.termination_manager
        count = dict.fromkeys(("reached", "bumped into something, or fell", "not there in 25 s"), 0)
        finished = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        way, seconds = 0.0, 0.0
        obs, _ = env.reset()
        start = env.command_manager.get_term("goal").to_go.clone()
        with torch.inference_mode():
            while bool((finished < args.episodes).any()):
                took = env.episode_length_buf.clone() + 1
                obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]) if policy else shortest_way(env))
                done = terminated | truncated
                counts = done & (finished < args.episodes)
                bad = (ends.get_term("touched") | ends.get_term("flipped")) & counts
                there = ends.get_term("reached") & counts & ~bad
                for name, which in zip(count, (there, bad, counts & ~bad & ~there), strict=True):
                    count[name] += int(which.sum())
                way += float((start[there] - REACHED).sum())
                seconds += float(took[there].sum()) * env.step_dt
                finished += counts
                start[done] = env.command_manager.get_term("goal").to_go[done]
        total = args.num_envs * args.episodes
        print(f"\n{args.policy}: {total} goals on floors it has never seen")
        for name, n in count.items():
            print(f"  {name:32s} {n:5d}  {100 * n / total:5.1f} %")
        print(f"  speed along the shortest way     {way / max(seconds, 1e-9):5.2f} m/s, when it got there", flush=True)
        env.close()


if __name__ == "__main__":
    main()
