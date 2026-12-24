# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Convert a checkpoint of rsl-rl 3 (Isaac Lab 2.x) to the format of rsl-rl 5 (Isaac Lab 3.0).

rsl-rl 3 saved actor and critic as one model, rsl-rl 5 saves two models with other names for the weights.

    python scripts/convert_rslrl_checkpoint.py OLD.pt NEW.pt --verify    # also compare the outputs, on the CPU
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

DEFAULT_AGENT_CFG = (
    "quadruped_lab.tasks.locomotion.config.custom_quad.agents.rsl_rl_ppo_cfg:CustomQuadRoughPPORunnerCfg"
)
LOG_STD_HINT = (
    "the checkpoint stores log_std: the agent cfg needs actor=RslRlMLPModelCfg(..., "
    "distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type='log'))"
)


class CheckpointFormatError(RuntimeError):
    """The input is not a checkpoint of rsl-rl 3 or older."""


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint on the CPU, without running code from the file."""
    return torch.load(path, map_location="cpu", weights_only=True)


def _layers(weights: dict[str, torch.Tensor], net: str) -> list[int]:
    """Numbers of the linear layers of the ``actor`` or ``critic``. The activations between them count too."""
    return sorted(int(match[1]) for key in weights if (match := re.fullmatch(rf"{net}\.(\d+)\.weight", key)))


def describe_old_model(weights: dict[str, torch.Tensor]) -> dict:
    """Layer sizes and kind of standard deviation, read from the shapes and names of the weights."""
    info = {}
    for net in ("actor", "critic"):
        shapes = [weights[f"{net}.{i}.weight"].shape for i in _layers(weights, net)]
        if not shapes:
            raise CheckpointFormatError(f"no '{net}.N.weight' tensors found")
        info[net] = {
            "input_dim": shapes[0][1],
            "hidden_dims": [shape[0] for shape in shapes[:-1]],
            "output_dim": shapes[-1][0],
            "obs_normalizer": f"{net}_obs_normalizer._mean" in weights,
        }
    if "std" in weights:
        info |= {"std_type": "scalar", "std": weights["std"], "agent_cfg_hint": None}
    elif "log_std" in weights:
        info |= {"std_type": "log", "std": weights["log_std"].exp(), "agent_cfg_hint": LOG_STD_HINT}
    else:
        raise CheckpointFormatError("no 'std' or 'log_std': a std that depends on the state is not supported")
    info["num_actions"] = info["std"].numel()
    if info["actor"]["output_dim"] != info["num_actions"]:
        raise CheckpointFormatError("actor output size does not match the std size")
    return info


def convert_checkpoint(old: dict) -> tuple[dict, dict]:
    """Return the converted checkpoint and the description of its model."""
    if "model_state_dict" not in old:
        raise CheckpointFormatError(f"expected key 'model_state_dict', found {sorted(old)}")
    weights = old["model_state_dict"]
    info = describe_old_model(weights)

    new_names = {"std": ("actor", "distribution.std_param"), "log_std": ("actor", "distribution.log_std_param")}
    for net in ("actor", "critic"):
        for buffer in ("_mean", "_var", "_std", "count"):
            new_names[f"{net}_obs_normalizer.{buffer}"] = (net, f"obs_normalizer.{buffer}")
        for i in _layers(weights, net):
            for kind in ("weight", "bias"):
                new_names[f"{net}.{i}.{kind}"] = (net, f"mlp.{i}.{kind}")
    unknown = sorted(weights.keys() - new_names.keys())
    if unknown:
        raise CheckpointFormatError(f"unexpected tensors in model_state_dict: {unknown}")

    models = {"actor": {}, "critic": {}}
    for old_name, (net, new_name) in new_names.items():
        if old_name in weights:
            models[net][new_name] = weights[old_name].clone()

    # Adam numbers its parameters. Both versions number them alike: std, actor layers, critic layers.
    optimizer = old.get("optimizer_state_dict")
    if optimizer is not None:
        _check_optimizer(optimizer, [v for m in models.values() for k, v in m.items() if "obs_normalizer" not in k])
    new = {
        "actor_state_dict": models["actor"],
        "critic_state_dict": models["critic"],
        "optimizer_state_dict": optimizer,
        "iter": old.get("iter", 0),
        "infos": old.get("infos"),
    }
    return new, info


def _check_optimizer(optimizer: dict, parameters: list[torch.Tensor]) -> None:
    ids = [i for group in optimizer["param_groups"] for i in group["params"]]
    if len(ids) != len(parameters):
        raise CheckpointFormatError(f"the optimizer has {len(ids)} parameters, the models have {len(parameters)}")
    for i, parameter in zip(ids, parameters, strict=True):
        state = optimizer["state"].get(i, {})
        if "exp_avg" in state and state["exp_avg"].shape != parameter.shape:
            raise CheckpointFormatError(
                f"optimizer state {i} has shape {tuple(state['exp_avg'].shape)}, expected {tuple(parameter.shape)}"
            )


def save_checkpoint(checkpoint: dict, output: Path, force: bool) -> None:
    """Write the checkpoint. An existing file is only replaced with ``force``, and only by a complete one."""
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; pass --force to overwrite it")
    output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_name(output.name + ".tmp")
    torch.save(checkpoint, unfinished)
    unfinished.replace(output)


def old_forward(weights: dict[str, torch.Tensor], net: str, obs: torch.Tensor) -> torch.Tensor:
    """What rsl-rl 3 computed with these weights, written out by hand."""
    x = obs
    if f"{net}_obs_normalizer._mean" in weights:
        x = (x - weights[f"{net}_obs_normalizer._mean"]) / (weights[f"{net}_obs_normalizer._std"] + 1e-2)
    layers = _layers(weights, net)
    for i in layers:
        x = torch.nn.functional.linear(x, weights[f"{net}.{i}.weight"], weights[f"{net}.{i}.bias"])
        if i != layers[-1]:
            x = torch.nn.functional.elu(x)
    return x


def _build_runner(agent_cfg_spec: str, info: dict, obs: torch.Tensor) -> object:
    """The rsl-rl runner that ``isaaclab play`` would build, on an env that only has the given observations."""
    from tensordict import TensorDict

    from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    module, name = agent_cfg_spec.split(":")
    agent_cfg = getattr(importlib.import_module(module), name)()
    agent_cfg.device = "cpu"
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    groups = {group for names in agent_cfg.obs_groups.values() for group in names}
    if groups != {"policy"}:
        raise ValueError(f"only agents on the 'policy' observations can be compared, not on {sorted(groups)}")
    std_type = getattr(agent_cfg.actor.distribution_cfg, "std_type", "scalar")
    if std_type != info["std_type"]:
        raise ValueError(
            f"{agent_cfg_spec} has std_type={std_type!r}, the checkpoint {info['std_type']!r}. "
            f"{info['agent_cfg_hint'] or ''}"
        )
    env = SimpleNamespace(
        num_envs=len(obs),
        num_actions=info["num_actions"],
        max_episode_length=1000,
        episode_length_buf=torch.zeros(len(obs), dtype=torch.long),
        device="cpu",
        cfg={},
        get_observations=lambda: TensorDict({"policy": obs}, batch_size=[len(obs)]),
    )
    return create_rsl_rl_runner(env, agent_cfg, log_dir=None)


def verify(old_path: Path, new_path: Path, agent_cfg_spec: str, num_samples: int, seed: int) -> dict:
    """Compare the converted checkpoint in rsl-rl 5 with the old weights on random observations."""
    old = load_checkpoint(old_path)
    weights = old["model_state_dict"]
    info = describe_old_model(weights)

    obs = torch.randn(num_samples, info["actor"]["input_dim"], generator=torch.Generator().manual_seed(seed))
    obs[: num_samples // 2] *= 3.0  # also reach the flat part of the ELU
    runner = _build_runner(agent_cfg_spec, info, obs)
    runner.load(str(new_path))
    observations = runner.env.get_observations()
    with tempfile.TemporaryDirectory() as tmp:  # the file that `isaaclab play` exports
        runner.export_policy_to_jit(path=tmp, filename="policy.pt")
        jit_policy = torch.jit.load(Path(tmp) / "policy.pt", map_location="cpu")

    with torch.inference_mode():
        old_actions, old_values = old_forward(weights, "actor", obs), old_forward(weights, "critic", obs)
        new_actions = runner.get_inference_policy(device="cpu")(observations)
        new_values = runner.alg.critic(observations)
        distribution = runner.alg.get_policy().distribution
        distribution.update(new_actions)
        jit_actions = jit_policy(obs)

    def difference(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max())

    return {
        "old_checkpoint": str(old_path),
        "new_checkpoint": str(new_path),
        "agent_cfg": agent_cfg_spec,
        "actor_model": type(runner.alg.actor).__name__,
        "obs_dim": info["actor"]["input_dim"],
        "num_actions": info["num_actions"],
        "actor_hidden_dims": info["actor"]["hidden_dims"],
        "critic_hidden_dims": info["critic"]["hidden_dims"],
        "obs_normalizer_in_old_checkpoint": info["actor"]["obs_normalizer"] or info["critic"]["obs_normalizer"],
        "loaded_iteration": runner.current_learning_iteration,
        "checkpoint_iteration": old["iter"],
        "optimizer_lr": runner.alg.optimizer.param_groups[0]["lr"],
        "num_samples": num_samples,
        "max_abs_diff_actions": difference(new_actions, old_actions),
        "max_abs_diff_values": difference(new_values, old_values),
        "max_abs_diff_std": difference(distribution.std[0], info["std"]),
        "max_abs_action": float(old_actions.abs().max()),
        "max_abs_diff_jit_export": difference(jit_actions, old_actions),
    }


def main() -> int:
    """Convert and/or compare. Returns 1 if the outputs differ by more than ``--atol``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, help="checkpoint of rsl-rl 3 or older")
    parser.add_argument("output", type=Path, help="where the converted checkpoint goes")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    parser.add_argument("--verify", action="store_true", help="compare the outputs after the conversion")
    parser.add_argument("--verify-only", action="store_true", help="do not convert, only compare")
    parser.add_argument("--agent-cfg", default=DEFAULT_AGENT_CFG, help="module:Class of the matching PPO settings")
    parser.add_argument("--num-samples", type=int, default=4096, help="number of random observations to compare on")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random observations")
    parser.add_argument("--atol", type=float, default=1e-5, help="largest difference that is accepted")
    parser.add_argument("--report", type=Path, default=None, help="JSON file for the comparison")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("OUTPUT must differ from INPUT")

    if not args.verify_only:
        try:
            new, info = convert_checkpoint(load_checkpoint(args.input))
            save_checkpoint(new, args.output, force=args.force)
        except (CheckpointFormatError, FileExistsError) as error:
            parser.error(str(error))
        actor, critic = info["actor"], info["critic"]
        print(f"[convert] {args.input} -> {args.output} (iteration {new['iter']})")
        print(f"[convert] actor {actor['input_dim']} -> {actor['hidden_dims']} -> {info['num_actions']}")
        print(f"[convert] critic {critic['input_dim']} -> {critic['hidden_dims']} -> 1")
        if info["agent_cfg_hint"]:
            print(f"[convert] NOTE: {info['agent_cfg_hint']}")
        if not args.verify:
            return 0

    report = verify(args.input, args.output, args.agent_cfg, args.num_samples, args.seed)
    print(json.dumps(report, indent=2))
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    worst = max(value for key, value in report.items() if key.startswith("max_abs_diff"))
    if worst > args.atol or report["loaded_iteration"] != report["checkpoint_iteration"]:
        print(f"[verify] FAILED: max abs diff {worst:.3e}, accepted {args.atol}", file=sys.stderr)
        return 1
    print(f"[verify] OK: max abs diff {worst:.3e} <= {args.atol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
