# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""``scripts/convert_rslrl_checkpoint.py``: the converted networks compute what the old ones did."""

from collections.abc import Callable
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("tensordict")

from rsl_rl.models import MLPModel
from tensordict import TensorDict

import convert_rslrl_checkpoint as conv


def _random_weights(net_dims: list[int], num_actions: int) -> dict[str, torch.Tensor]:
    """Actor and critic of an rsl-rl 3 model with the given layer sizes."""
    weights = {}
    for net, out in (("actor", num_actions), ("critic", 1)):
        dims = [*net_dims, out]
        for i in range(len(dims) - 1):
            weights[f"{net}.{2 * i}.weight"] = torch.randn(dims[i + 1], dims[i]) * 0.05
            weights[f"{net}.{2 * i}.bias"] = torch.randn(dims[i + 1]) * 0.05
    return weights


def _model(
    state_dict: dict, obs: TensorDict, name: str, outputs: int, layers: list[int], **settings: object
) -> MLPModel:
    model = MLPModel(obs, {name: ["policy"]}, name, outputs, layers, "elu", **settings)
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def test_checkpoint_with_observation_normalizer() -> None:
    """rsl-rl 5 loads the converted weights and computes the same outputs."""
    torch.manual_seed(0)
    weights = {"std": torch.rand(12) + 0.1, **_random_weights([235, 512, 256, 128], 12)}
    for net in ("actor", "critic"):
        weights[f"{net}_obs_normalizer._mean"] = torch.randn(1, 235)
        weights[f"{net}_obs_normalizer._var"] = torch.rand(1, 235) + 0.5
        weights[f"{net}_obs_normalizer._std"] = weights[f"{net}_obs_normalizer._var"].sqrt()
        weights[f"{net}_obs_normalizer.count"] = torch.tensor(1000)
    old = {"model_state_dict": weights, "optimizer_state_dict": None, "iter": 7, "infos": None}
    new, info = conv.convert_checkpoint(old)
    assert info["actor"]["obs_normalizer"] and info["num_actions"] == 12
    assert set(new["actor_state_dict"]) == {"distribution.std_param"} | {
        f"mlp.{i}.{k}" for i in (0, 2, 4, 6) for k in ("weight", "bias")
    } | {f"obs_normalizer.{b}" for b in ("_mean", "_var", "_std", "count")}

    obs = TensorDict({"policy": torch.randn(64, 235)}, batch_size=[64])
    normal = {"class_name": "GaussianDistribution", "init_std": 1.0}
    layers = [512, 256, 128]
    actor = _model(new["actor_state_dict"], obs, "actor", 12, layers, obs_normalization=True, distribution_cfg=normal)
    critic = _model(new["critic_state_dict"], obs, "critic", 1, layers, obs_normalization=True)
    with torch.inference_mode():
        assert torch.allclose(actor(obs), conv.old_forward(weights, "actor", obs["policy"]), atol=1e-6)
        assert torch.allclose(critic(obs), conv.old_forward(weights, "critic", obs["policy"]), atol=1e-6)


def test_checkpoint_with_log_std_needs_a_matching_agent_cfg(tmp_path: Path) -> None:
    """It converts too, but the default settings are refused with a hint."""
    torch.manual_seed(1)
    weights = {"log_std": torch.log(torch.rand(12) * 0.5 + 0.1), **_random_weights([48, 64, 64], 12)}
    old = {"model_state_dict": weights, "optimizer_state_dict": None, "iter": 3, "infos": None}
    new, info = conv.convert_checkpoint(old)
    assert info["std_type"] == "log" and "std_type='log'" in info["agent_cfg_hint"]
    assert "distribution.log_std_param" in new["actor_state_dict"]

    obs = TensorDict({"policy": torch.randn(16, 48)}, batch_size=[16])
    normal = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"}
    actor = _model(new["actor_state_dict"], obs, "actor", 12, [64, 64], distribution_cfg=normal)
    with torch.inference_mode():
        assert torch.allclose(actor(obs), conv.old_forward(weights, "actor", obs["policy"]), atol=1e-6)
        actor.distribution.update(actor(obs))
        assert torch.allclose(actor.distribution.std[0], weights["log_std"].exp(), atol=1e-6)

    pytest.importorskip("isaaclab_rl")
    old_path, new_path = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save(old, old_path)
    conv.save_checkpoint(new, new_path, force=False)
    with pytest.raises(ValueError, match="std_type='log'"):
        conv.verify(old_path, new_path, conv.DEFAULT_AGENT_CFG, 8, 0)


def test_released_checkpoint_equals_the_original(require_file: Callable[[Path], Path]) -> None:
    """The released policy gives exactly the outputs of the one trained in Isaac Lab 2.x."""
    pytest.importorskip("isaaclab_rl")
    folder = Path(__file__).parents[1] / "checkpoints_2x"
    old_path = require_file(folder / "height_scanner_model.pt")
    new_path = require_file(folder / "height_scanner_model_rslrl5.pt")
    report = conv.verify(old_path, new_path, conv.DEFAULT_AGENT_CFG, 1024, 0)
    assert report["obs_dim"] == 235 and report["num_actions"] == 12
    assert report["loaded_iteration"] == report["checkpoint_iteration"] == 13900
    assert max(v for k, v in report.items() if k.startswith("max_abs_diff")) == 0.0
