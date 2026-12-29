"""Load trained policies, and make one out of two. Imports without a simulator and without PyTorch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv

    Policy = Callable[[torch.Tensor], torch.Tensor]

HEIGHT_SCAN = slice(48, None)  # of the inputs of a walking policy: the ground at 187 points around the robot


def load_policy(checkpoint: str, env: ManagerBasedRLEnv, device: str, task: str) -> tuple[torch.nn.Module, str]:
    """``(policy, kind)`` from an exported policy ("torchscript") or a training checkpoint of ``task`` ("rsl_rl").

    ``policy(obs)`` gives the actions.
    """
    import torch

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

    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    agent_cfg.device = device
    runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions), agent_cfg)
    runner.load(str(path), map_location=device)
    runner.alg.eval_mode()
    policy = runner.alg.get_policy().as_jit().to(device)
    policy.eval()
    return policy, "rsl_rl"


def by_ground(level: Policy, rough: Policy) -> Policy:
    """One walking policy out of two: ``level`` where every point of the ground around the robot is within 1 cm of
    their mean height, ``rough`` where one of them is 3 cm or more off, and a mix of both in between."""

    def policy(obs: torch.Tensor) -> torch.Tensor:
        scan = obs[:, HEIGHT_SCAN]
        uneven = (scan - scan.mean(dim=1, keepdim=True)).abs().amax(dim=1, keepdim=True)
        share = ((0.03 - uneven) / 0.02).clamp(0.0, 1.0)
        return share * level(obs) + (1.0 - share) * rough(obs)

    return policy
