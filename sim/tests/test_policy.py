"""Loading a policy from the two kinds of files that a training leaves behind."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from drone_lab.policy import by_ground, load_policy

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


def test_the_ground_decides_which_policy_walks():
    def one_point(height):  # the scan is how far the ground is below the robot
        return torch.cat([torch.tensor([-height]), torch.zeros(186)])

    level = torch.zeros(187)
    slope = 0.1 * torch.linspace(-0.8, 0.8, 187)  # 6 deg over the length of the scan
    step = 0.06 * (torch.arange(187) < 93)
    scans = torch.stack(
        [level, level - 0.1, one_point(0.005), one_point(0.015), one_point(-0.025), one_point(0.035), step, slope]
    )
    body = torch.rand(len(scans), 48)

    policy = by_ground(lambda obs: torch.ones(len(obs), 12), lambda obs: torch.zeros(len(obs), 12))
    share = policy(torch.cat([body, scans], dim=1))
    assert share.shape == (8, 12) and bool((share == share[:, :1]).all())
    on_level, crouching, pebble, stone, hole, block, step, slope = share[:, 0].tolist()
    assert on_level == crouching == pebble == 1.0
    assert (stone, hole) == pytest.approx((0.75, 0.25), abs=0.02)
    assert block == slope == 0.0 and step == pytest.approx(0.0, abs=0.01)


def test_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_policy(str(tmp_path / "policy.pt"), None, "cpu", TASK)
