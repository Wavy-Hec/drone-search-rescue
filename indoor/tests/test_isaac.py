"""The building, the laser and the training task in Isaac Lab. The three walks need Isaac Sim and a few minutes."""

from __future__ import annotations

import importlib.util
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("quadruped_lab")

import torch

from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from indoor_sar.building import block_of_floors
from indoor_sar.isaac.navigation import CHECKPOINT, NavigationEnvCfg
from indoor_sar.isaac.navigation_terms import COLUMNS, FLOOR_SIZE, RAYS, shortest_way
from indoor_sar.isaac.scene import (
    LASER_HEIGHT,
    LASER_RANGE,
    RESOLUTION,
    WALL_HEIGHT,
    building_mesh,
    building_terrain,
    laser,
    people_on_floor,
    scan,
)
from indoor_sar.isaac.walking import exported_policy, mlp_policy
from indoor_sar.people import SIZES
from indoor_sar.pilot import PROGRAM, area_seen
from indoor_sar.standin import cast, make_floor

ROOT = Path(__file__).resolve().parents[2]
needs_policy = pytest.mark.skipif(not CHECKPOINT.is_file(), reason="run scripts/download_assets.sh")
needs_isaac_sim = pytest.mark.skipif(not importlib.util.find_spec("isaacsim"), reason="needs Isaac Sim")
needs_pilot = pytest.mark.skipif(not PROGRAM.is_file(), reason="scripts/check.sh lidar_slam explorer builds the pilot")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def exact_ranges(grid: np.ndarray, at: np.ndarray, heading: float, rays: int) -> np.ndarray:
    """What a perfect laser would measure on the floor plan."""
    return cast(grid, RESOLUTION, at, heading - math.pi + 2 * math.pi * np.arange(rays) / rays, LASER_RANGE)


def test_the_mesh_has_a_wall_where_the_floor_plan_has_one():
    cfg = building_terrain((5, 6), columns=2, floor_size=(12.0, 12.0)).sub_terrains["building"]
    cfg.size = (24.0, 12.0)
    meshes, origin = building_mesh(0.0, cfg)
    np.testing.assert_allclose(origin, [12.0, 6.0, 0.0])
    grid = block_of_floors([5, 6], 2)
    height = np.zeros(grid.shape)
    for mesh in meshes[1:]:  # the first is the ground
        (x0, y0, z0), (x1, y1, z1) = mesh.bounds
        assert (z0, z1) == pytest.approx((0.0, WALL_HEIGHT))
        a, b, c, d = (round(v / RESOLUTION) for v in (y0, y1, x0, x1))
        height[a:b, c:d] = z1
    np.testing.assert_array_equal(height > 0, grid)
    assert meshes[0].bounds[1][2] == pytest.approx(0.0)


def test_the_people_of_a_floor_lie_on_it():
    empty = building_terrain((5, 6), columns=2, floor_size=(12.0, 12.0)).sub_terrains["building"]
    cfg = building_terrain((5, 6), columns=2, floor_size=(12.0, 12.0), people=True).sub_terrains["building"]
    cfg.size = empty.size = (24.0, 12.0)
    building = len(building_mesh(0.0, empty)[0])
    bodies = building_mesh(0.0, cfg)[0][building:]
    people = [(corner, body) for seed, corner in ((5, 0.0), (6, 12.0)) for body in people_on_floor(seed, (12.0, 12.0))]
    assert len(bodies) == len(people) > 4
    for mesh, (corner, body) in zip(bodies, people, strict=True):
        length, width, height = SIZES[body.pose]
        assert mesh.volume == pytest.approx(length * width * height)
        assert mesh.bounds[:, 2] == pytest.approx([0.0, height])
        assert body.away(mesh.vertices[:, :2] - (corner, 0.0)) == pytest.approx(0.0, abs=1e-6)  # its corners


@pytest.mark.parametrize("fixed", [False, True])
def test_the_scan_is_what_the_robot_sees(fixed):
    """A robot that leans and looks to the left, and a wall at a distance of its own for each of 36 directions."""
    pose = quat_from_euler_xyz(*(torch.tensor([v]) for v in (math.radians(15.0), 0.0, math.radians(100.0))))
    at, up = torch.tensor([[3.0, -2.0, 0.7]]), torch.tensor([[0.0, 0.0, LASER_HEIGHT]])
    angles = -math.pi + 2 * math.pi * torch.arange(36) / 36
    distance = 1.0 + 0.1 * torch.arange(36.0)
    rays = torch.stack([angles.cos(), angles.sin(), torch.zeros(36)], dim=1)
    if fixed:
        hits = at + quat_apply(pose, up) + distance[:, None] * quat_apply(pose.expand(36, 4), rays)
        expected = distance
    else:  # the rays are those of the world: the robot's first one, backwards, points to 100 - 180 degrees
        hits = at + up + distance[:, None] * rays
        expected = distance.roll(-10)
    data = {"ray_hits_w": hits[None], "pos_w": at, "quat_w": pose}
    sensor = SimpleNamespace(
        cfg=laser("body", 36, level=not fixed),
        data=SimpleNamespace(**{k: SimpleNamespace(torch=v) for k, v in data.items()}),
    )
    robot = SimpleNamespace(data=SimpleNamespace(heading_w=SimpleNamespace(torch=torch.tensor([math.radians(100.0)]))))
    env = SimpleNamespace(scene={"laser": sensor, "robot": robot})
    torch.testing.assert_close(scan(env, 36)[0], expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(scan(env, 12)[0], expected[::3], atol=1e-5, rtol=0)


@needs_policy
def test_the_exported_policy_is_the_trained_one():
    policy, exported = mlp_policy(CHECKPOINT), torch.jit.load(exported_policy(CHECKPOINT))
    seen = torch.randn(4, 235)
    with torch.inference_mode():
        torch.testing.assert_close(exported(seen), policy(seen))
        assert policy(seen).shape == (4, 12)


def test_the_export_belongs_to_the_checkpoint_that_is_there_now(tmp_path):
    """Also when that is an older file which was put back: ``mv`` does not touch the time of a file."""
    checkpoint, seen = tmp_path / "policy.pt", torch.randn(3, 6)
    for age in (0.0, 1000.0):
        layers = torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.ELU(), torch.nn.Linear(4, 2))
        torch.save({"actor_state_dict": {f"mlp.{k}": v for k, v in layers.state_dict().items()}}, checkpoint)
        os.utime(checkpoint, 2 * (time.time() - age,))
        with torch.inference_mode():
            torch.testing.assert_close(torch.jit.load(exported_policy(checkpoint))(seen), layers(seen))


def test_a_checkpoint_with_more_than_numbers_in_it_is_refused(tmp_path):
    """Loading any other object can run code from the file."""
    torch.save({"actor_state_dict": {}, "infos": SimpleNamespace()}, tmp_path / "policy.pt")
    with pytest.raises(pickle.UnpicklingError, match="weights_only"):
        mlp_policy(tmp_path / "policy.pt")


@needs_policy
def test_play_uses_floors_that_were_not_trained_on():
    cfg = NavigationEnvCfg()
    trained = set(cfg.commands.goal.seeds)
    assert cfg.decimation * cfg.sim.dt == pytest.approx(0.1)
    cfg.play_mode()
    assert not trained & set(cfg.commands.goal.seeds)
    assert cfg.scene.terrain.terrain_generator.sub_terrains["building"].seeds == cfg.commands.goal.seeds


@needs_policy
def test_nothing_loads_usd_before_isaac_sim_has_started():
    """Isaac Sim aborts at the start when the task's settings have loaded USD (``pxr``) already."""
    code = """
import sys
class NoUsd:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "pxr":
            raise ImportError("USD is loaded too early")
sys.meta_path.insert(0, NoUsd())
import indoor_sar.isaac
from isaaclab_tasks.utils import parse_env_cfg
parse_env_cfg("Indoor-Navigation-Custom-Quad-v0", num_envs=4).play_mode()
"""
    path = os.pathsep.join(str(ROOT / part) for part in ("indoor", "sim/src", "quadruped/src"))
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": path}
    )
    assert done.returncode == 0, done.stderr[-2000:]


@needs_policy
@needs_isaac_sim
def test_the_walk_is_recorded_as_the_robot_saw_it(tmp_path):
    script = ROOT / "indoor" / "scripts" / "isaac_slam.py"
    options = ["--seed", "468", "--range-noise", "0", "--device", DEVICE, "--out", tmp_path]
    done = subprocess.run([sys.executable, script, *options], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]

    scans = np.loadtxt(tmp_path / "floor_468.log", skiprows=1)
    truth = np.loadtxt(tmp_path / "floor_468.truth.tum")
    assert len(scans) == len(truth) > 20
    np.testing.assert_allclose(np.diff(scans[:, 0]), 0.1, atol=1e-6)
    assert np.hypot(*(truth[-1, 1:3] - truth[0, 1:3])) > 1.0  # it did walk
    grid = make_floor(468)[0]
    for ranges, pose in zip(scans[:, 4:], truth, strict=True):
        exact = exact_ranges(grid, pose[1:3], 2 * math.atan2(pose[6], pose[7]), 360)
        both = np.isfinite(ranges) & np.isfinite(exact)
        assert both.mean() > 0.95
        assert np.median(np.abs(ranges[both] - exact[both])) < 0.01


def explore(out: Path, floors: str, minutes: str, *more: str) -> list[list[str]]:
    """Run ``isaac_explore.py``, and return the words of the table it prints. The last line is not one of a robot."""
    script = ROOT / "indoor" / "scripts" / "isaac_explore.py"
    options = ["--floors", floors, "--minutes", minutes, "--device", DEVICE, "--out", out, *more]
    done = subprocess.run([sys.executable, script, *options], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    lines = done.stdout.splitlines()
    begin = next(i for i, line in enumerate(lines) if line.startswith("floor  end"))
    return [line.split() for line in lines[begin + 1 :]]


@needs_policy
@needs_isaac_sim
@needs_pilot
def test_two_robots_explore_their_floors_and_come_back(tmp_path):
    *table, last = explore(tmp_path, "203-204", "5")
    assert " ".join(last[:4]) == "2 of 2 robots" and " ".join(last[-2:]) == "0 fell"
    for seed, line in zip((203, 204), table, strict=True):
        assert line[:2] == [str(seed), "back"]
        seen, whole = area_seen(tmp_path / f"film_{seed}", make_floor(seed)[0], RESOLUTION, 0.55)
        assert seen > 0.99 * whole > 30.0
        assert line[4:8] == [f"{seen:.0f}", "of", f"{whole:.0f}", "m2"]
        # nobody tells the robot where in the building it is and in which direction it looks
        way = np.loadtxt(tmp_path / f"floor_{seed}.truth.tum")
        assert way[0, 1:] == pytest.approx([0, 0, 0, 0, 0, 0, 1], abs=1e-6)
        distances = np.hypot(way[:, 1], way[:, 2])
        assert distances.max() > 4.0
        assert distances[-1] < 0.6
        odometry = np.loadtxt(tmp_path / f"floor_{seed}.log", skiprows=1, usecols=(1, 2))
        assert np.hypot(*(odometry - way[:, 1:3]).T).max() > 0.1  # and this drifts away from where it is


@needs_policy
@needs_isaac_sim
@needs_pilot
def test_a_robot_finds_somebody_and_walks_round_them(tmp_path):
    """Rubble closes the door of the first room. There is one person in it, and five are elsewhere."""
    line, last = explore(tmp_path, "306", "4", "--people")
    assert line[:2] == ["306", "back"] and " ".join(last[:4]) == "1 of 1 robots"
    assert line[-7:-4] == ["1", "of", "6"]  # found
    assert line[-3:] == ["0", "0.0", "s"]  # others taken for people, and how long it was over somebody


@needs_policy
@needs_isaac_sim
@needs_pilot
def test_every_robot_does_as_it_is_told(tmp_path):
    """In the training task one robot in ten stands, whatever it is told."""
    explore(tmp_path, "200-223", "0.1")
    ways = {seed: np.loadtxt(tmp_path / f"floor_{seed}.truth.tum")[:, 1:3] for seed in range(200, 224)}
    assert [seed for seed, way in ways.items() if np.hypot(*way.T).max() < 0.4] == []


@needs_policy
@needs_isaac_sim
def test_a_robot_that_knows_the_way_reaches_its_goals():
    """The whole task: walking, laser, ways, rewards and endings."""
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


def walk_down_the_shortest_way() -> None:
    import argparse

    import gymnasium as gym

    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import parse_env_cfg

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(["--device", DEVICE])
    task = "Indoor-Navigation-Custom-Quad-v0"
    torch.manual_seed(0)
    cfg = parse_env_cfg(task, device=DEVICE, num_envs=8)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        goal, robot = env.command_manager.get_term("goal"), env.scene["robot"].data
        ends, paid = dict.fromkeys(("reached", "touched", "flipped", "time_out"), 0), 0.0
        with torch.inference_mode():
            obs, _ = env.reset()
            assert obs["policy"].shape == (8, 12 + RAYS)
            grid = block_of_floors(list(goal.cfg.seeds), COLUMNS, FLOOR_SIZE)
            middle = 0.5 * RESOLUTION * np.array(grid.shape[::-1])
            for at, heading, ranges in zip(
                robot.root_pos_w.torch.cpu(), robot.heading_w.torch.cpu(), scan(env, RAYS).cpu(), strict=True
            ):
                exact, ranges = exact_ranges(grid, at[:2].numpy() + middle, float(heading), RAYS), ranges.numpy()
                both = np.isfinite(exact) & np.isfinite(ranges)
                assert both.mean() > 0.9
                assert np.median(np.abs(ranges[both] - exact[both])) < 0.02
            for _ in range(120):
                _, reward, _, _, _ = env.step(shortest_way(env))
                paid += float(reward.sum())
                for name in ends:
                    ends[name] += int(env.termination_manager.get_term(name).sum())
        print(ends, f"paid {paid:.1f}")
        assert ends["reached"] >= 5 and ends["touched"] + ends["flipped"] <= 1
        assert paid > 5.0 * ends["reached"]  # 5 for the goal, 2 for every metre on the way there
        env.close()


if __name__ == "__main__":
    walk_down_the_shortest_way()
