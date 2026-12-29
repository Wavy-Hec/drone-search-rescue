"""``scripts/rescue_finale.py``: its plans, and its walk with a stand-in for the simulator."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = str(PROJECT / "scripts" / "rescue_finale.py")
RUBBLE_TASK = "DroneLab-Rescue-CustomQuad-Rubble-v0"  # the default robot's


@pytest.fixture
def isaaclab():
    """Isaac Lab and its terrain generator, or skip. The script needs both, also for a plan."""
    pytest.importorskip("isaaclab.app")
    pytest.importorskip("trimesh")


def _cli(out: Path, *args: str, code: int = 0) -> tuple[str, dict]:
    """``(stdout, plan.json)`` of the script with ``--plan_only``, which has to end with exit code ``code``."""
    r = subprocess.run(
        [sys.executable, SCRIPT, "--plan_only", "--out", str(out), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        cwd=str(PROJECT),
    )
    assert r.returncode == code, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout, json.loads((out / "plan.json").read_text())


def test_the_default_plan_goes_to_a_lying_person_in_the_crater(isaaclab, tmp_path):
    from drone_lab.teaming.robots import ROBOTS

    out = tmp_path / "default"
    stdout, plan = _cli(out)
    assert plan["robot"] == "custom_rubble" and plan["map_mode"] == "ground_truth" and plan["sar_seed"] == 0
    assert plan["traversability_cfg"] == ROBOTS["custom_rubble"].traversability.to_dict()
    assert plan["start_xy"] == [-23.0, -18.0]  # the landing pad
    goal = plan["goal_pin"]
    assert goal["class"] == "person" and goal["pose"].startswith("lying")
    assert 15.0 <= np.hypot(goal["x"] + 23.0, goal["y"] + 18.0) <= 25.0
    assert plan["plan"]["success"] and plan["goal_check"] is None  # the pins are the truth here
    assert min(plan["path_z"]) < -1.0 and plan["plan"]["goal_snap_m"] < 2.0  # down on the crater floor
    assert len(plan["path_xy"]) == len(plan["path_z"]) > 100
    assert (out / "plan.png").stat().st_size > 50_000 and (out / "traversability.npz").is_file()
    assert not (out / "summary.json").exists()
    # every stop within 2.5 m of person_08 is on ground steeper than 17 deg: no approach
    assert plan["plan"]["approach"] is None and plan["approach_cfg"]["stand_off_m"] == 1.0
    assert "approach: no stop 1 m or more from the person's footprint and within 2.25 m of their centre" in stdout

    # and the route is the one of --standoff 0, point for point
    stdout, nearest = _cli(tmp_path / "standoff0", "--standoff", "0")
    assert nearest["goal_pin"] == goal and nearest["plan"]["approach"] is None and nearest["approach_cfg"] is None
    assert "approach:" not in stdout
    assert nearest["path_xy"] == plan["path_xy"] and nearest["plan"] == plan["plan"]


def test_no_approach_is_planned_to_the_landing_pad(isaaclab, tmp_path):
    stdout, pad = _cli(tmp_path, "--goal_pin", "landing_pad_00", "--start", "0", "-22")
    assert pad["goal_pin"]["class"] == "landing_pad" and pad["plan"]["success"] and pad["plan"]["length_m"] > 20.0
    assert pad["plan"]["approach"] is None and pad["approach_cfg"] is None and "approach:" not in stdout


def test_the_go2_plans_on_the_plain_terrain_without_an_approach(isaaclab, tmp_path):
    from drone_lab.teaming.robots import ROBOTS

    options = ("--robot", "go2", "--plain_terrain", "--goal", "-16", "5", "--person_pose", "standing")
    stdout, plan = _cli(tmp_path, *options)
    assert plan["robot"] == "go2" and plan["sar_seed"] is None and plan["pins_source"] == "none"
    assert plan["plan"]["success"] and plan["person_xy"] == [-16.0, 5.0]
    assert plan["traversability_cfg"] == ROBOTS["go2"].traversability.to_dict()
    assert plan["approach_cfg"] is None and "approach:" not in stdout


def test_the_default_plan_on_site_2_ends_in_an_approach(isaaclab, tmp_path):
    from drone_lab.teaming.finale.plan import goal_footprints
    from drone_lab.teaming.finale.site import load_site
    from drone_lab.teaming.outcome import outline_distance
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.robots import ROBOTS
    from drone_lab.teaming.traversability import compute_traversability

    stdout, plan = _cli(tmp_path / "approach", "--sar_seed", "2")
    a, goal = plan["plan"]["approach"], plan["goal_pin"]
    assert a is not None and a["flaws"] == [] and a["leg_m"] == 2.0 and "approach: stops 1.00 m" in stdout
    assert plan["approach_cfg"]["stand_off_m"] == 1.0 and goal["class"] == "person" and goal["pose"]
    path, stop = np.array(plan["path_xy"]), np.array(a["stop_xy"])
    centre, outline = np.array([goal["x"], goal["y"]]), np.array(goal["footprint_xy"])
    assert np.allclose(path[-1], stop, atol=1e-4) and abs(outline_distance(stop, outline)[0] - 1.0) < 0.01
    # the last 2 m of the route are straight, along the heading at the stop, which looks at the person's centre
    heading = np.array([np.cos(a["yaw"]), np.sin(a["yaw"])])
    assert heading @ (centre - stop) / np.linalg.norm(centre - stop) > np.cos(np.radians(0.5))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    leg = path[s >= s[-1] - a["leg_m"] - 1e-6]
    assert len(leg) >= 20 and np.abs((leg - stop) @ np.array([-heading[1], heading[0]])).max() < 1e-3
    assert np.allclose(leg[0], a["leg_start_xy"], atol=0.01)

    # naming the default plans the same, down to the last number
    _, named = _cli(tmp_path / "named", "--sar_seed", "2", "--standoff", "1")
    assert {**named, "created": None} == {**plan, "created": None}

    stdout, nearest = _cli(tmp_path / "nearest", "--sar_seed", "2", "--standoff", "0")
    assert nearest["goal_pin"]["id"] == goal["id"] and nearest["plan"]["approach"] is None
    assert nearest["approach_cfg"] is None and "approach:" not in stdout
    assert outline_distance(np.array(nearest["path_xy"][-1]), outline)[0] < 0.9
    # it is plan_path's route to the person's centre on the script's own map
    site = load_site(_options(_load_finale(), "--sar_seed", "2", "--standoff", "0"))
    pin = next(p for p in site.pins if p.id == goal["id"])
    tmap = compute_traversability(
        site.elevation,
        site.grid,
        ROBOTS["custom_rubble"].traversability,
        footprints=goal_footprints(site.pins, [pin], "lying"),
        obstacles=site.obstacles,
    )
    direct = plan_path(tmap, site.start, pin.xy, max_goal_snap_m=2.5)
    assert nearest["path_xy"] == np.round(direct.path_xy, 4).tolist()
    assert nearest["plan"] == json.loads(json.dumps(direct.to_dict()))


# what a walk's summary measures of each robot's stop next to the person
STOP_KEYS = (
    "stand_off_m",
    "closing_m",
    "body_gap_min_m",
    "facing_error_deg",
    "hold_drift_m",
    "top_speed_mps",
    "steep_yaw_rate_max",
)


def _load_finale():
    """``scripts/rescue_finale.py`` as a module."""
    spec = importlib.util.spec_from_file_location("rescue_finale", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _options(finale, *argv: str):
    args, _ = finale.make_parser().parse_known_args(argv)
    finale.check_options(args)
    return args


class _WalkEnv:
    """The rescue env as far as the script's walk uses it.

    The task's own path-following command drives kinematic robots (``_world.Walker``), 0.2 m apart at the start of the
    route. They never fall or run out of time. Step ``fail_at`` raises ``error``.
    """

    def __init__(self, env_cfg, fail_at: int | None = None, error: BaseException | None = None):
        import torch

        from drone_lab.tasks.rescue.mdp.commands import PathFollowCommand

        class FlatGroundCommand(PathFollowCommand):
            def terrain_height(self, xy):
                return np.zeros(len(np.asarray(xy, dtype=float).reshape(-1, 2)))

        n = self.num_envs = env_cfg.scene.num_envs
        self.device = "cpu"
        self.step_dt = env_cfg.sim.dt * env_cfg.decimation
        self.unwrapped = self
        data = SimpleNamespace(
            **{k: SimpleNamespace(torch=torch.zeros(n, 3)) for k in ("root_pos_w", "root_lin_vel_b", "root_ang_vel_b")},
            heading_w=SimpleNamespace(torch=torch.zeros(n)),
        )
        self.robot = SimpleNamespace(cfg=SimpleNamespace(init_state=SimpleNamespace(pos=(0.0, 0.0, 0.7))), data=data)
        self.scene = {"robot": self.robot}
        registry = SimpleNamespace(clear_debug_vis_callback=lambda term: None, add_debug_vis_callback=lambda t: None)
        self.sim = SimpleNamespace(vis_marker_registry=registry)
        self.termination_manager = SimpleNamespace(active_terms=[], terminated=torch.zeros(n, dtype=torch.bool))
        env_cfg.commands.base_velocity.debug_vis = False
        self.term = FlatGroundCommand(env_cfg.commands.base_velocity, self)
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)
        self.walkers = []
        self.closed = False
        self.steps_left, self.error = fail_at, error

    def _publish(self):
        import torch

        d = self.robot.data
        d.root_pos_w.torch[:] = torch.tensor([[*w.xy, 0.7] for w in self.walkers])
        d.heading_w.torch[:] = torch.tensor([w.yaw for w in self.walkers])
        d.root_lin_vel_b.torch[:] = torch.tensor([[w.velocity[0], w.velocity[1], 0.0] for w in self.walkers])
        d.root_ang_vel_b.torch[:] = torch.tensor([[0.0, 0.0, w.velocity[2]] for w in self.walkers])

    def _obs(self):
        import torch

        return {"policy": torch.zeros(self.num_envs, 235)}  # level ground

    def reset(self, seed=None):
        from _world import Walker

        self.seed = seed
        x, y, _, yaw = self.term.route_pose(0.0)
        side = np.array([-np.sin(yaw), np.cos(yaw)])
        self.walkers = [Walker(np.array([x, y]) + 0.2 * (k - 0.5) * side, yaw) for k in range(self.num_envs)]
        self._publish()
        self.term.reset()
        return self._obs(), {}

    def step(self, actions):
        import torch

        self.actions = actions
        if self.steps_left is not None:
            self.steps_left -= 1
            if self.steps_left < 0:
                raise self.error
        for w, command in zip(self.walkers, self.term.command.numpy().astype(float), strict=True):
            w.step(tuple(command), self.step_dt)
        self._publish()
        self.term.compute(self.step_dt)  # as in the env: the command follows the robots after the physics
        none = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._obs(), torch.zeros(self.num_envs), none, none.clone(), {}

    def close(self):
        self.closed = True


@pytest.fixture
def walk_modules():
    for module in ("isaaclab.app", "isaaclab_tasks", "gymnasium", "torch", "trimesh", "quadruped_lab"):
        pytest.importorskip(module)


class _Launcher:
    """In place of ``launch_simulation``, which closes Isaac Sim at the end of its block. That ends the process, with
    an ``exit_status`` that depends on what leaves the block."""

    exit_status: int | None = None

    @contextlib.contextmanager
    def __call__(self, env_cfg, args):
        try:
            yield
            self.exit_status = 0
        except KeyboardInterrupt:
            self.exit_status = 130
            raise
        except Exception:
            self.exit_status = 1
            raise


@pytest.fixture
def launcher():
    return _Launcher()


@pytest.fixture
def walk(walk_modules, launcher, monkeypatch, tmp_path):
    """Run the script with :class:`_WalkEnv` as the simulator: ``walk(*argv)`` returns the env, ``plan.json``,
    ``summary.json`` and ``summary.txt``. The run folder is ``tmp_path``."""
    import gymnasium
    import torch

    finale = _load_finale()
    envs, what_happens = [], {}

    def make(task, cfg):
        envs.append(_WalkEnv(cfg, **what_happens))
        return envs[-1]

    def load_policy(checkpoint, env, device, task):
        calm = float(Path(checkpoint).name == "walk_flat.pt")
        return (lambda obs: torch.full((obs.shape[0], 12), calm)), "stand-in"

    monkeypatch.setattr(finale, "launch_simulation", launcher)
    monkeypatch.setattr(finale, "load_policy", load_policy)
    monkeypatch.setattr(gymnasium, "make", make)

    def run(*argv: str, **events):
        what_happens.update(events)
        assert finale.main([*argv, "--out", str(tmp_path)]) == 0
        (env,) = envs
        assert env.closed
        plan, summary = (json.loads((tmp_path / name).read_text()) for name in ("plan.json", "summary.json"))
        return env, plan, summary, (tmp_path / "summary.txt").read_text()

    return run


def test_the_stand_off_not_given_is_the_robots_own():
    pytest.importorskip("isaaclab.app")
    from drone_lab.teaming.approach import ApproachCfg
    from drone_lab.teaming.finale.plan import approach_settings
    from drone_lab.teaming.finale.summary import approach_line
    from drone_lab.teaming.robots import ROBOTS

    finale = _load_finale()

    def approach(*argv: str) -> ApproachCfg | None:
        args = _options(finale, *argv)
        return approach_settings(args.standoff, finale.robot_profile(args).lookahead_m)

    default = _options(finale)
    assert default.robot == "custom_rubble" and ROBOTS["custom_rubble"].stand_off_m == 1.0
    assert default.standoff == 1.0 and default.tour is None
    assert approach() == approach("--standoff", "1") == ApproachCfg()
    assert ApproachCfg().stand_off_m == 1.0 and approach("--standoff", "0.5").stand_off_m == 0.5
    for robot in ("custom", "go2"):
        assert ROBOTS[robot].stand_off_m == 0.0 and approach("--robot", robot) is None
        assert _options(finale, "--robot", robot).standoff == 0.0
        assert approach("--robot", robot, "--standoff", "1") == ApproachCfg()
    for argv in (("--standoff", "0"), ("--tour",), ("--tour", "3"), ("--tour", "--standoff", "0")):
        assert _options(finale, *argv).standoff == 0.0 and approach(*argv) is None, argv
    with pytest.raises(SystemExit, match="drop --standoff"):  # a tour keeps its own stops
        _options(finale, "--tour", "--standoff", "1")
    # the legs follow the walk's look-ahead: the follower stops at the line across a leg at least that long
    wide = approach("--lookahead", "1.0")
    assert (wide.stand_off_m, wide.lookahead_m, wide.leg_min_m, wide.leg_m) == (1.0, 1.0, 1.0, 2.2)
    # summary.txt tells a stop that was asked for and not found from one that was not asked for
    none = "  approach         : none, the route ends at the free cell nearest the person"
    asked = (
        "  approach         : none, no stop 1 m or more from the person's footprint passes the rules: the planned "
        "route ends at the free cell nearest them"
    )
    assert approach_line({"approach": None, "approach_cfg": ApproachCfg().to_dict()}) == asked
    assert approach_line({"approach": None, "approach_cfg": None}) == none
    assert approach_line({"approach": None}) == none  # a summary written before the key


def test_two_robots_stop_a_metre_from_the_person(walk, tmp_path):
    from drone_lab.teaming.outcome import approach_walk_metrics

    env, plan, s, text = walk("--sar_seed", "2", "--num_envs", "2")
    approach = plan["plan"]["approach"]
    assert approach is not None and s["approach"] == approach
    assert s["approach_cfg"] == plan["approach_cfg"] and s["approach_cfg"]["stand_off_m"] == 1.0
    assert env.term.planned_route.final_leg_m == approach["leg_m"] == 2.0
    assert all(f.stops_at_line for f in env.term.followers)
    assert (s["robots"], s["arrivals"], s["strict_successes"]) == (2, 2, 2)
    assert "NaN" not in (tmp_path / "summary.json").read_text()
    keys = [
        "env", "success", "arrived", "strict_success", "strict_failure", "hold_completed", "falls_after_arrival",
        "success_distance_m", "outcome", "time_s", "walked_length_m", "falls", "fall_events",
        "final_distance_to_person_m", "final_distance_to_goal_m", "final_distance_to_true_person_m", "progress_m",
        "cross_track_mean_m", "cross_track_max_m", "mean_speed_mps", "min_clearance_m", "closest_object",
        "closest_object_m", "objects_touched", *STOP_KEYS,
    ]  # fmt: skip
    assert all(list(e) == keys for e in s["envs"])
    assert all(s[k] == s["envs"][0][k] for k in keys)  # robot 0 at the top
    # stopped a few centimetres short of the line, 1 m from the outline, facing the person's centre
    for e in s["envs"]:
        assert 1.0 < e["stand_off_m"] < 1.1 and e["facing_error_deg"] < 3.0 and 0.0 <= e["closing_m"] < 0.06, e
        assert e["body_gap_min_m"] > 0.4 and e["top_speed_mps"] < 0.75 and e["hold_drift_m"] < 0.06
    # the same from walk.csv (positions to 0.1 mm), the person's outline and the planning map's slope
    rows = np.genfromtxt(tmp_path / "walk.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    layers = np.load(tmp_path / "traversability.npz")
    x0, y0, res, nx, ny = layers["grid"]
    goal = plan["goal_pin"]
    outline, centre = np.array(goal["footprint_xy"]), [goal["x"], goal["y"]]
    for e in s["envs"]:
        r = rows[rows["env"] == e["env"]]
        ix = np.clip(((r["x"] - x0) / res).astype(int), 0, int(nx) - 1)
        iy = np.clip(((r["y"] - y0) / res).astype(int), 0, int(ny) - 1)
        m = approach_walk_metrics(
            r["t"], np.column_stack([r["x"], r["y"]]), r["yaw"], np.hypot(r["vx_b"], r["vy_b"]), r["cmd_wz"],
            layers["slope_deg"][iy, ix], e["time_s"], r["t"][-1], outline, centre,
        )  # fmt: skip
        for k in STOP_KEYS:
            assert abs(m[k] - e[k]) < (0.05 if k == "facing_error_deg" else 2e-3), (k, m[k], e[k])
    assert "approach         : a 2.0 m straight leg to a stop 1.00 m from the person's footprint" in text
    assert f"next to person   : stand-off {s['stand_off_m']:.2f} m from their outline" in text
    assert "stops            : stand-off 1.0" in text and "(2 robots)" in text


def test_with_standoff_0_the_robot_stops_near_the_end_of_the_route(walk):
    from drone_lab.teaming.outcome import outline_distance

    env, plan, s, text = walk("--sar_seed", "2", "--standoff", "0")
    assert plan["plan"]["approach"] is None and plan["approach_cfg"] is None
    assert "approach" in s and s["approach"] is None and s["approach_cfg"] is None
    assert env.term.planned_route.final_leg_m == 0.0 and not any(f.stops_at_line for f in env.term.followers)
    assert (s["robots"], s["arrivals"], s["strict_successes"]) == (1, 1, 1)
    # the route ends 0.77 m from person_04's outline; the robot stops up to 0.35 m short of its end
    planned = outline_distance(np.array(plan["path_xy"][-1]), np.array(plan["goal_pin"]["footprint_xy"]))[0]
    assert all(k in s for k in STOP_KEYS) and planned < 0.9 and planned < s["stand_off_m"] < planned + 0.35
    assert 0.05 < s["final_distance_to_goal_m"] <= 0.35 and s["facing_error_deg"] > 3.0
    assert "approach         : none, the route ends at the free cell nearest the person" in text
    assert f"next to person   : stand-off {s['stand_off_m']:.2f} m from their outline" in text


def test_the_summary_says_when_no_stop_passed(walk):
    env, plan, s, text = walk()
    assert plan["plan"]["approach"] is None and s["approach"] is None
    assert s["approach_cfg"] == plan["approach_cfg"] and s["approach_cfg"]["stand_off_m"] == 1.0
    assert env.term.planned_route.final_leg_m == 0.0 and not any(f.stops_at_line for f in env.term.followers)
    assert "approach         : none, no stop 1 m or more from the person's footprint passes the rules" in text


def test_on_level_ground_the_calm_policy_walks(walk):
    env, _, s, text = walk("--sar_seed", "2")
    assert bool((env.actions == 1.0).all())
    assert Path(s["checkpoint"]).name == "walk_rubble.pt" and Path(s["level_checkpoint"]).name == "walk_flat.pt"
    assert "/ walk_rubble.pt (stand-in), on level ground walk_flat.pt" in text
    assert env.seed == 0


def test_one_policy_everywhere(walk):
    env, _, s, text = walk("--sar_seed", "2", "--no_level_policy")
    assert bool((env.actions == 0.0).all())
    assert s["level_checkpoint"] is None and "/ walk_rubble.pt (stand-in)" in text


def test_a_walk_on_the_plain_terrain(walk):
    env, plan, s, _ = walk("--plain_terrain", "--goal", "-23", "-10", "--standoff", "0")
    assert plan["person_xy"] == [-23.0, -10.0] and s["sar_seed"] is None
    assert (s["arrivals"], s["strict_successes"]) == (1, 1)


def test_the_final_leg_is_at_least_the_look_ahead_long(walk, tmp_path):
    # by default the route on site 8 ends in a leg shorter than this look-ahead
    _, short = _cli(tmp_path / "short", "--sar_seed", "8")
    assert short["plan"]["approach"]["leg_m"] == 0.8
    env, plan, s, _ = walk("--sar_seed", "8", "--lookahead", "1.0")
    leg = plan["plan"]["approach"]["leg_m"]
    assert plan["approach_cfg"]["lookahead_m"] == plan["approach_cfg"]["leg_min_m"] == 1.0 and leg >= 1.0
    assert env.term.planned_route.final_leg_m == leg and all(f.cfg.lookahead_m == 1.0 for f in env.term.followers)
    assert all(f.stops_at_line for f in env.term.followers) and s["strict_successes"] == 1


def test_a_robot_without_a_policy_is_refused_before_the_simulator_starts(walk, launcher):
    with pytest.raises(SystemExit, match="has no default policy: pass --checkpoint"):
        walk("--robot", "go2", "--plain_terrain", "--goal", "-23", "-10")
    assert launcher.exit_status is None


@pytest.mark.parametrize(
    ("error", "exit_status", "interrupted"),
    [
        (RuntimeError("simulated PhysX failure"), 1, "walk loop error: RuntimeError: simulated PhysX failure"),
        (KeyboardInterrupt(), 130, "stopped with Ctrl+C"),
    ],
)
def test_a_walk_that_breaks_off_is_saved_and_ends_with_an_error(
    walk, launcher, tmp_path, error, exit_status, interrupted
):
    with pytest.raises(type(error)):
        walk("--plain_terrain", "--goal", "-23", "-10", "--standoff", "0", fail_at=50, error=error)
    assert launcher.exit_status == exit_status
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["interrupted"] == interrupted and np.isclose(summary["sim_time_s"], 1.0)
    assert (tmp_path / "walk.csv").exists()


@pytest.fixture
def approach_plan(walk_modules):
    """The plan of the default robot to a stop 1 m from a person lying along x at (16, 6) on flat ground."""
    from _world import World, flat
    from drone_lab.mapping import GridSpec
    from drone_lab.teaming.approach import ApproachCfg, plan_approach
    from drone_lab.teaming.finale.plan import RescuePlan
    from drone_lab.teaming.finale.site import Site
    from drone_lab.teaming.inputs import Pin
    from drone_lab.teaming.robots import ROBOTS
    from drone_lab.teaming.traversability import Footprint, compute_traversability

    grid = GridSpec(0.0, 0.0, 0.25, 80, 48)
    corners = ((15.1, 5.7), (16.9, 5.7), (16.9, 6.3), (15.1, 6.3))
    person = Footprint(16.0, 6.0, math.hypot(0.9, 0.3), "person", polygon=corners)
    pin = Pin("person_00", "person", 16.0, 6.0, pose="lying_back", polygon=corners)
    z, start = World(flat).drone_map(grid), np.array([2.0, 6.0])
    site = Site(
        elevation=z, grid=grid, mode="ground_truth", source="", label="", obstacles=None, apron_cells=0, pins=[pin],
        pins_source="", drone_pins=False, start=start, requested_start=start, objects=[], people=[pin],
    )  # fmt: skip
    tmap = compute_traversability(z, grid, ROBOTS["custom_rubble"].traversability, [person])
    route = plan_approach(tmap, start, person)
    assert route.approach is not None, route.message
    return RescuePlan(site, tmap, route, pin, [pin], person=person, approach_cfg=ApproachCfg(), goal_check=None)


def test_the_command_gets_the_final_leg_of_the_plan(approach_plan):
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401  (registers the tasks)
    from drone_lab.teaming.planner import plan_path

    finale = _load_finale()
    args = _options(finale, "--replan")
    nearest = plan_path(approach_plan.tmap, (2.0, 6.0), approach_plan.goal.xy, max_goal_snap_m=2.5)
    for route, leg in ((approach_plan.route, approach_plan.route.approach.leg_m), (nearest, 0.0)):
        env_cfg = parse_env_cfg(RUBBLE_TASK, device="cpu")
        finale.configure_env(env_cfg, args, finale.robot_profile(args), replace(approach_plan, route=route), 60.0)
        assert env_cfg.commands.base_velocity.final_leg_m == leg


def test_a_robot_that_plans_again_ends_in_an_approach_too(approach_plan):
    import torch

    from _world import World, flat
    from drone_lab.tasks.rescue.rescue_env_cfg import MAPPING_SENSOR
    from drone_lab.teaming.approach import footprint_distance, plan_approach
    from drone_lab.teaming.finale.sensing import WalkSensing, new_route_planner

    finale = _load_finale()
    cfg = finale.onboard_cfg(_options(finale, "--replan"))
    person, route = approach_plan.person, approach_plan.route
    plan_fn = new_route_planner(approach_plan, cfg.replanning)
    same = plan_approach(approach_plan.tmap, (4.0, 7.0), person, max_goal_snap_m=2.5, max_start_snap_m=2.0)
    assert plan_fn(approach_plan.tmap, np.array([4.0, 7.0])).to_dict() == same.to_dict()
    # without an approach, new routes are planned with A* to the person
    assert new_route_planner(replace(approach_plan, approach_cfg=None), cfg.replanning) is None

    # the robot at the start, its range sensor (the simulator's pattern) seeing a box on the route 5 m ahead
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route.path_xy, axis=0), axis=1))])
    cx, cy = route.path_xy[int(np.searchsorted(s, 5.0))]
    world = World(flat, [(cx - 0.5, cx + 0.5, cy - 0.5, cy + 0.5, 0.6)])
    hits = torch.tensor(world.lidar(np.array([*route.path_xy[0], 0.6]), channels=24, horizontal_step_deg=1.5)[None])
    mapper = SimpleNamespace(
        num_rays=hits.shape[1],
        cfg=SimpleNamespace(mesh_prim_paths=["/World/ground", "/World/box"], max_distance=8.0),
        data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits)),
    )
    env = SimpleNamespace(num_envs=1, step_dt=0.02, scene={MAPPING_SENSOR: mapper})
    new_routes = []
    term = SimpleNamespace(
        progress_s=np.zeros(1), set_route=lambda e, xy, final_leg_m: new_routes.append((e, xy, final_leg_m))
    )
    sensing = WalkSensing(cfg, approach_plan, env, term)
    replanner = sensing.onboard.robots[0].replanner
    assert sensing.mapper is mapper and sensing.scanner is None
    assert replanner.final_leg_m == route.approach.leg_m

    heading = route.path_xy[5] - route.path_xy[0]
    pose = np.array([[*route.path_xy[0], 0.7]]), np.array([np.arctan2(heading[1], heading[0])])
    walking = np.ones(1, dtype=bool)
    assert sensing.update(0, 0.02, *pose, walking) == []  # seen once: not yet
    assert sensing.update(10, 0.22, *pose, walking) == [0]
    ((robot, new_route, leg),) = new_routes
    assert robot == 0 and np.array_equal(new_route, replanner.route_xy) and leg == replanner.final_leg_m >= 0.8
    assert replanner.events[-1].reason == "blocked" and "approach: stops 1.00 m" in replanner.events[-1].message
    assert abs(footprint_distance(person, new_route[-1:])[0] - 1.0) < 1e-6
    outside = np.maximum(np.abs(new_route - [cx, cy]) - 0.5, 0.0)
    assert np.hypot(*outside.T).min() > 0.3


def test_the_outline_a_stop_is_measured_against():
    pytest.importorskip("isaaclab.app")
    from drone_lab.teaming.finale.plan import PERSON_RADIUS
    from drone_lab.teaming.finale.summary import person_outline
    from drone_lab.teaming.inputs import Pin

    finale = _load_finale()
    plain = _options(finale, "--plain_terrain", "--person_pose", "standing")
    goal = Pin("goal", "person", 3.0, -2.0)
    circle = person_outline(goal, plain)
    assert circle.shape == (72, 2)
    assert np.allclose(np.linalg.norm(circle - goal.xy, axis=1), PERSON_RADIUS["standing"])
    lying = Pin("goal", "person", 3.0, -2.0, pose="lying_face_up")  # a pose of its own counts first
    assert np.allclose(np.linalg.norm(person_outline(lying, plain) - goal.xy, axis=1), PERSON_RADIUS["lying"])
    corners = ((15.1, 5.7), (16.9, 5.7), (16.9, 6.3), (15.1, 6.3))
    pin = Pin("person_00", "person", 16.0, 6.0, polygon=corners)
    assert np.array_equal(person_outline(pin, _options(finale)), np.array(corners))


def test_stop_metrics_leave_out_what_is_not_known(approach_plan):
    from drone_lab.teaming.finale.summary import stop_metrics
    from drone_lab.teaming.finale.walk_log import RobotWalk, WalkRow
    from drone_lab.teaming.outcome import approach_walk_metrics

    def row(t, x, y, yaw, vx, vy, cmd_vx, cmd_wz, mode="track"):
        return WalkRow(t, 0, x, y, 0.7, yaw, vx, vy, 0.0, cmd_vx, 0.0, cmd_wz, 0.0, 0.0, 0.0, 0.0, 0, mode)

    tmap, pin, outline = approach_plan.tmap, approach_plan.goal, np.array(approach_plan.person.polygon)
    # up x = 16 to 1.2 m short of the person's outline at 0.7 m/s, then a 2 s hold, a row every 0.25 s
    t = 0.25 * np.arange(30)
    y = np.concatenate([np.linspace(1.0, 4.5, 20), np.full(10, 4.5)])
    speed = np.where(np.arange(30) < 20, 0.7, 0.0)
    rows = [row(ti, 16.0, yi, math.pi / 2, vi, 0.0, vi, 0.1) for ti, yi, vi in zip(t, y, speed, strict=True)]
    walk = RobotWalk(reached_t=4.75, held_t=7.25)
    m = stop_metrics(rows, tmap, walk, pin, outline)
    xy = np.column_stack([np.full(30, 16.0), y])
    slope = tmap.sample(tmap.slope_deg, xy)
    direct = approach_walk_metrics(
        t, xy, np.full(30, math.pi / 2), speed, np.full(30, 0.1), slope, 4.75, 7.25, outline, pin.xy
    )
    assert m == direct and math.isclose(m["stand_off_m"], 1.2) and m["facing_error_deg"] == 0.0
    nan = math.nan
    unknown = [row(1.1, nan, nan, nan, nan, nan, 0.7, 0.1), row(7.2, 16.0, 5.5, nan, 0.0, 0.0, 0.0, 0.0, "goal")]
    assert stop_metrics(sorted([*rows, *unknown], key=lambda r: r.t), tmap, walk, pin, outline) == m
    assert stop_metrics(rows, tmap, walk, None, None)["stand_off_m"] is None


def test_the_stop_is_the_one_of_the_person_nearest_to_the_goal():
    from drone_lab.teaming.finale.plan import nearest_person
    from drone_lab.teaming.inputs import Pin

    # site 9: a pin 0.3 m off person_04, and person_10 nearer to where the robot stops
    person_04, person_10 = Pin("person_04", "person", -4.645, -12.445), Pin("person_10", "person", -5.795, -10.367)
    drone_pin = Pin("pin_7", "person", -4.4, -12.6)
    assert nearest_person([person_10, person_04], drone_pin.xy) is person_04
    assert nearest_person([person_10, person_04], np.array([-5.882, -11.705])) is person_10
    assert nearest_person([], drone_pin.xy) is None


def _perfect_survey_map():
    """The terrain ground truth on the survey grid (40 m area), as a drone survey would map it perfectly."""
    from drone_lab.mapping import GridSpec, ground_truth_map
    from drone_lab.paths import Area
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    grid = GridSpec.for_survey(Area(-20.0, 20.0, -20.0, 20.0), 0.25)
    z, _ = ground_truth_map(*generate_terrain_mesh(SURVEY_TERRAIN_CFG), grid, supersample=3)
    return z, grid


def _write_survey_run(run: Path, z: np.ndarray, grid) -> None:
    run.mkdir()
    np.save(run / "elevation_map.npy", z.astype(np.float32))
    (run / "map_meta.json").write_text(json.dumps({"source": "test", "grid": grid.to_dict()}))


def test_survey_site_apron_matches_the_terrain_ground_truth(isaaclab, tmp_path):
    from drone_lab.mapping import ground_truth_map
    from drone_lab.teaming.inputs import extend_with_apron, load_elevation, survey_site_bounds
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    terrain, site = survey_site_bounds()
    assert terrain == (-20.0, 20.0, -20.0, 20.0) and site == (-26.0, 26.0, -26.0, 26.0)
    _write_survey_run(tmp_path / "survey", *_perfect_survey_map())
    z, grid, _ = load_elevation(tmp_path / "survey")
    z2, g2, apron = extend_with_apron(z, grid, terrain, site)
    truth, _ = ground_truth_map(*generate_terrain_mesh(SURVEY_TERRAIN_CFG), g2, supersample=3)
    assert apron.sum() == 16928 and np.isfinite(truth[apron]).all()
    assert np.abs(z2[apron] - truth[apron]).max() < 1e-6


def test_a_plan_on_a_survey_map_starts_on_the_landing_pad(isaaclab, tmp_path):
    z, grid = _perfect_survey_map()
    xs, ys = grid.cell_centers()
    z[np.ix_((ys > 8.0) & (ys < 14.0), (xs > 8.0) & (xs < 14.0))] = np.nan  # an area the drone did not see
    _write_survey_run(tmp_path / "survey", z, grid)
    pins = [
        {"class": "landing_pad", "x": -23.0, "y": -18.0},
        {"class": "person", "x": -4.5, "y": -12.5, "pose": "lying"},
        {"class": "person", "x": -16.0, "y": 5.0, "pose": "standing"},
    ]
    (tmp_path / "pins.json").write_text(json.dumps({"pins": pins}))
    survey = ("--run", str(tmp_path / "survey"), "--pins", str(tmp_path / "pins.json"))
    common = ("--robot", "go2", "--plain_terrain", *survey)

    # the map does not reach the pad on the border, so the border is added
    stdout, plan = _cli(tmp_path / "pad", *common)
    assert "added the site's flat apron" in stdout and plan["map_mode"] == "drone_map"
    assert plan["start_xy"] == plan["start_requested_xy"] == [-23.0, -18.0] and plan["apron_cells"] == 16928
    assert plan["grid"] == {"x_min": -26.125, "y_min": -26.125, "resolution": 0.25, "nx": 209, "ny": 209}
    assert plan["plan"]["success"] and plan["person_xy"] == [-4.5, -12.5]
    assert np.linalg.norm(np.subtract(plan["path_xy"][0], [-23.0, -18.0])) < 0.2

    stdout, plan = _cli(tmp_path / "no_apron", *common, "--no_apron")
    assert "WARNING: the start [-23.0, -18.0] is outside the map" in stdout and "onto the map edge" in stdout
    assert plan["start_xy"] == [-19.625, -18.0] and plan["apron_cells"] == 0 and plan["grid"]["nx"] == 161

    # a start in the unseen area is reported once, not once per person
    stdout, plan = _cli(tmp_path / "blocked", *common, "--start", "11", "11", code=2)
    assert plan["plan"]["failure"] == "start_blocked"
    assert stdout.count("no route from the start") == 1 and "no route to person" not in stdout


def test_a_plan_on_a_mission_report_uses_the_drones_pins(isaaclab, tmp_path):
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    z, grid = _perfect_survey_map()
    person = next(o for o in scenario_for(SarSiteCfg(seed=0)).ground_truth()["objects"] if o["name"] == "person_08")
    report = tmp_path / "mission"
    (report / "maps").mkdir(parents=True)
    np.save(report / "maps" / "elevation_mean.npy", z.astype(np.float32))
    (report / "maps" / "grid.json").write_text(json.dumps({"elevation_grid": grid.to_dict(), "area": [-20, 20]}))
    pins = [
        {"id": 1, "class": "landing_pad", "x": -22.8, "y": -18.1, "confirmed": True},
        # person_08 of site 0 (lying in the crater), pinned 0.3 m off
        {"id": 2, "class": "person", "x": person["x"] + 0.3, "y": person["y"], "confirmed": True},
        {"id": 3, "class": "person", "x": 5.0, "y": 5.0, "confidence": 0.4, "confirmed": False},
    ]
    frame = "world (local ENU: x east, y north, z up) [m]"
    (report / "detections.json").write_text(json.dumps({"frame": frame, "objects": pins}))

    stdout, plan = _cli(tmp_path / "out", "--report", str(report))
    assert plan["map_mode"] == "drone_map" and plan["pins_source"].endswith("detections.json")
    assert [p["id"] for p in plan["pins"]] == ["1", "2"]  # confirmed pins only, no ground truth
    assert plan["apron_cells"] > 0 and plan["start_xy"] == [-23.0, -18.0]  # the site's landing pad
    assert plan["plan"]["success"] and plan["goal_pin"]["id"] == "2"
    check = plan["goal_check"]
    assert (check["true_person"], check["pose"]) == ("person_08", "lying_side")
    assert abs(check["pin_error_m"] - 0.3) < 1e-3
    assert "check: the pin marks person_08" in stdout
    # the default robot looks for a stop next to the pin's circle, and none passes in the crater
    assert plan["plan"]["approach"] is None and plan["approach_cfg"]["stand_off_m"] == 1.0
    assert "approach: no stop 1 m or more from the person's footprint" in stdout

    # back to the landing pad's pin: no person, so no approach
    stdout, pad = _cli(tmp_path / "pad", "--report", str(report), "--goal_pin", "1", "--start", "0", "-22")
    assert pad["goal_pin"]["class"] == "landing_pad" and pad["plan"]["success"] and pad["plan"]["length_m"] > 20.0
    assert pad["plan"]["approach"] is None and pad["approach_cfg"] is None and "approach:" not in stdout
