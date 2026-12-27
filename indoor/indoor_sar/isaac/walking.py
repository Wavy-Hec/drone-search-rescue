"""The robot's walking policy: loading it with PyTorch alone, and using it on the flat floor of a building."""

from __future__ import annotations

from pathlib import Path

import torch

HEIGHT_RAYS = 187  # of the height scan the walking policies were trained with


def mlp_policy(checkpoint: str | Path) -> torch.nn.Sequential:
    """The actor of an RSL-RL checkpoint, which in this project is always linear layers with ELU between them."""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"{checkpoint} is missing (the walking policies: scripts/download_assets.sh)")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
    numbers = sorted(int(key.split(".")[1]) for key in weights if key.startswith("mlp.") and key.endswith(".weight"))
    layers: list[torch.nn.Module] = []
    for n in numbers:
        outputs, inputs = weights[f"mlp.{n}.weight"].shape
        layer = torch.nn.Linear(inputs, outputs)
        layer.load_state_dict({"weight": weights[f"mlp.{n}.weight"], "bias": weights[f"mlp.{n}.bias"]})
        layers += [layer, torch.nn.ELU()]
    return torch.nn.Sequential(*layers[:-1]).eval()


def exported_policy(checkpoint: str | Path) -> str:
    """Write the policy next to the checkpoint as TorchScript, which Isaac Lab's pre-trained policy action reads.

    Returns the path. A file that is there already may be the export of another policy, so it is always written again.
    """
    checkpoint = Path(checkpoint)
    out = checkpoint.with_name(f"{checkpoint.stem}_jit.pt")
    torch.jit.script(mlp_policy(checkpoint)).save(str(out))
    return str(out)


def flat_ground(env) -> torch.Tensor:
    """What the height scan of the walking policy (Isaac Lab's ``mdp.height_scan``) shows on a flat floor.

    The real one shows a wall beside the robot as a step of 1.2 m. The policy never met one in its training, and
    stumbles.
    """
    return (env.scene["robot"].data.root_pos_w.torch[:, 2:3] - 0.5).expand(-1, HEIGHT_RAYS)
