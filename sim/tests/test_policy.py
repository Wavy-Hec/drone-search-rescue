"""Loading a policy from the two kinds of files that a training leaves behind."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from drone_lab.policy import load_policy

TASK = "DroneLab-Survey-ARL-Robot-1-v0"


def test_an_exported_policy(tmp_path):
    network = torch.nn.Linear(3, 2)
    torch.jit.script(network).save(str(tmp_path / "policy.pt"))
    policy, kind = load_policy(str(tmp_path / "policy.pt"), None, "cpu", TASK)
    obs = torch.ones(1, 3)
    assert kind == "torchscript" and torch.equal(policy(obs), network(obs))


def test_a_training_checkpoint(tmp_path):
    for module in ("isaaclab_tasks", "isaaclab_rl", "rsl_rl"):
        pytest.importorskip(module)
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )

    from _task_cfgs import parse_agent

    class Env(ManagerBasedRLEnv):
        """What RSL-RL reads of an environment before the training."""

        cfg, num_envs, device, max_episode_length = None, 2, "cpu", 10
        action_manager = SimpleNamespace(total_action_dim=4)
        obs_buf = {"policy": torch.rand(2, 17)}
        unwrapped = property(lambda self: self)

        def __init__(self):
            pass

        def reset(self):
            return self.obs_buf, {}

        def close(self):
            pass

    env = Env()
    cfg = handle_deprecated_rsl_rl_cfg(parse_agent(TASK), check_rsl_rl_version())
    cfg.device = "cpu"
    runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=cfg.clip_actions), cfg)
    runner.save(str(tmp_path / "model_0.pt"))
    expected = runner.get_inference_policy(device="cpu")(RslRlVecEnvWrapper(env).get_observations())

    policy, kind = load_policy(str(tmp_path / "model_0.pt"), env, "cpu", TASK)
    assert kind == "rsl_rl" and torch.allclose(policy(env.obs_buf["policy"]), expected)


def test_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_policy(str(tmp_path / "policy.pt"), None, "cpu", TASK)
