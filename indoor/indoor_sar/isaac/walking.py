"""The robot's walking policy: as a network that needs nothing but PyTorch, and on the flat floor of a building."""

from __future__ import annotations

from pathlib import Path

import torch

__all__ = ["exported_policy", "flat_ground", "mlp_policy"]

HEIGHT_RAYS = 187
"""Of the height scan the walking policies were trained with."""


def mlp_policy(checkpoint: str | Path) -> torch.nn.Sequential:
    """The actor of an RSL-RL checkpoint: linear layers with ELU between them, as all policies of this project."""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"{checkpoint} is missing (the walking policies: scripts/download_assets.sh)")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    numbers = sorted(int(key.split(".")[1]) for key in weights if key.startswith("mlp.") and key.endswith(".weight"))
    layers: list[torch.nn.Module] = []
    for n in numbers:
        outputs, inputs = weights[f"mlp.{n}.weight"].shape
        layer = torch.nn.Linear(inputs, outputs)
        layer.load_state_dict({"weight": weights[f"mlp.{n}.weight"], "bias": weights[f"mlp.{n}.bias"]})
        layers += [layer, torch.nn.ELU()]
    return torch.nn.Sequential(*layers[:-1]).eval()


def exported_policy(checkpoint: str | Path) -> str:
    """Path of the policy as TorchScript, the form Isaac Lab's pre-trained policy action reads. Written next to the
    checkpoint when it is not there yet or older."""
    policy = mlp_policy(checkpoint)
    checkpoint = Path(checkpoint)
    out = checkpoint.with_name(f"{checkpoint.stem}_jit.pt")
    if not out.is_file() or out.stat().st_mtime < checkpoint.stat().st_mtime:
        torch.jit.script(policy).save(str(out))
    return str(out)


def flat_ground(env) -> torch.Tensor:
    """The height scan of the walking policy (Isaac Lab's ``mdp.height_scan``) over a flat floor.

    The real scan shows a wall beside the robot as a step of 1.2 m. The policy never met one in its training, and
    stumbles.
    """
    return (env.scene["robot"].data.root_pos_w.torch[:, 2:3] - 0.5).expand(-1, HEIGHT_RAYS)
