# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The rewards that make the robot walk well: calm steps, lifted feet, and standing still."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab_tasks")
torch = pytest.importorskip("torch")

STAND, WALK, TURN = [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.8]


def _tensor(values: object) -> SimpleNamespace:
    return SimpleNamespace(torch=torch.as_tensor(values))


def _env(commands: list[list[float]], **contacts: object) -> SimpleNamespace:
    """An env that only has what the rewards read: commands, and the contacts of the four feet."""
    times = {name: _tensor(value) for name, value in contacts.items() if name.endswith("time")}
    sensor = SimpleNamespace(
        data=SimpleNamespace(**times),
        compute_first_contact=lambda dt: _tensor(contacts["landed"]),
        compute_first_air=lambda dt: _tensor(contacts["lifted"]),
    )
    scene = type("Scene", (dict,), {"sensors": {"contact_forces": sensor}})()
    command = torch.tensor(commands)
    return SimpleNamespace(
        num_envs=len(commands),
        device="cpu",
        step_dt=0.02,
        scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


def _feet(name: str) -> object:
    from isaaclab.managers import SceneEntityCfg

    return SceneEntityCfg(name, body_ids=[0, 1, 2, 3])


def test_hasty_steps_cost_what_is_missing() -> None:
    """A foot that changes after half of the wanted time costs a half, whether it was in the air or on the ground."""
    from quadruped_lab.tasks.locomotion.mdp import hasty_steps

    no = [False] * 4
    env = _env(
        [WALK, WALK, TURN, STAND, WALK],
        landed=[[True, False, False, False], no, no, [True] * 4, [True, False, False, True]],
        lifted=[no, no, [False, True, False, False], no, no],
        last_air_time=[[0.14, 0.0, 0.0, 0.0], [0.01] * 4, [0.3] * 4, [0.01] * 4, [0.28, 0.0, 0.0, 0.5]],
        last_contact_time=[[0.0] * 4, [0.01] * 4, [0.3, 0.07, 0.3, 0.3], [0.01] * 4, [0.0] * 4],
    )
    cost = hasty_steps(env, "base_velocity", _feet("contact_forces"), shortest=0.28)
    assert cost.tolist() == pytest.approx([0.5, 0.0, 0.75, 0.0, 0.0])


def test_step_height_is_judged_when_the_foot_lands() -> None:
    """From the higher one of the two places the foot stood on, so it holds on stairs, too."""
    from quadruped_lab.tasks.locomotion.mdp import StepHeight

    def run(heights: list[float], on: list[bool], command: list[float] = WALK) -> list[float]:
        """The penalty in every step, for one foot. The other three stand."""
        env = _env([command], current_contact_time=[[0.0] * 4])
        cfg = SimpleNamespace(params={"asset_cfg": _feet("robot")})
        term, cost = StepHeight(cfg, env), []
        term.reset()
        for z, down in zip(heights, on, strict=True):
            env.scene["robot"] = SimpleNamespace(
                data=SimpleNamespace(body_pos_w=_tensor([[[0, 0, z]] + [[0, 0, 0.05]] * 3]))
            )
            env.scene.sensors["contact_forces"].data.current_contact_time = _tensor([[float(down), 1.0, 1.0, 1.0]])
            cost.append(float(term(env, "base_velocity", 0.08, _feet("contact_forces"), _feet("robot"))))
        return cost

    down_up_down = [True, False, False, False, True, True]
    assert run([0.05, 0.09, 0.13, 0.09, 0.05, 0.05], down_up_down) == pytest.approx([0.0] * 6, abs=1e-6)  # 8 cm
    assert run([0.05, 0.07, 0.09, 0.07, 0.05, 0.05], down_up_down) == pytest.approx([0, 0, 0, 0, 0.25, 0])  # 4 cm
    assert run([0.05, 0.15, 0.17, 0.10, 0.05, 0.05], down_up_down) == pytest.approx([0, 0, 0, 0, 0.25, 0])  # 12 cm
    # up a stair of 10 cm: 8 cm above the stair, not above the floor
    assert run([0.05, 0.15, 0.23, 0.19, 0.15, 0.15], down_up_down) == pytest.approx([0.0] * 6, abs=1e-6)
    assert run([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], down_up_down, STAND) == pytest.approx([0.0] * 6)


def test_standing_still_pays_with_all_feet_on_the_ground() -> None:
    from quadruped_lab.tasks.locomotion.mdp import stands_still

    down, one_up = [0.4, 0.1, 0.02, 3.0], [0.4, 0.1, 0.0, 3.0]
    env = _env([STAND, STAND, WALK, TURN], current_contact_time=[down, one_up, down, down])
    assert stands_still(env, "base_velocity", _feet("contact_forces")).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_the_rubble_task_pays_for_a_good_walk(resolve: Callable[..., tuple]) -> None:
    """A trot with calm, clear steps, judged by the feet. The old reward for long steps never got anywhere."""
    from quadruped_lab.tasks.locomotion.mdp import StepHeight, hasty_steps, stands_still

    rewards = resolve("Isaac-Velocity-Rubble-Custom-Quad-v0")[0].rewards
    assert rewards.feet_air_time is None
    trot = rewards.trot.params
    assert rewards.trot.weight > 0 and trot["synced_feet_pair_names"] == (
        ("FL_foot", "RR_foot"),
        ("FR_foot", "RL_foot"),
    )
    assert rewards.hasty_steps.func is hasty_steps and rewards.hasty_steps.weight < 0
    assert rewards.step_height.func is StepHeight and rewards.step_height.weight < 0
    assert rewards.stands_still.func is stands_still and rewards.stands_still.weight > 0
    for term in (rewards.hasty_steps, rewards.step_height, rewards.stands_still):
        assert term.params["sensor_cfg"].body_names == ".*_foot"
