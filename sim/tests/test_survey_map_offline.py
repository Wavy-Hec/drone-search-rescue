"""``scripts/survey_map.py`` without Isaac Sim: the real task config and terrain, but a stand-in for the simulator."""

from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gymnasium = pytest.importorskip("gymnasium")
pytest.importorskip("isaaclab.app")
pytest.importorskip("isaaclab_tasks")

import drone_lab.tasks.survey.mdp as survey_mdp  # noqa: E402
import drone_lab.video  # noqa: E402
from _viewer import FakeWriter, fake_sim, fake_visualizer  # noqa: E402
from drone_lab.carrot import advance_carrot, interpolate_path, pad_paths  # noqa: E402
from drone_lab.mapping import MeshHeightQuery, grid_offsets  # noqa: E402
from drone_lab.paths import build_env_paths, waypoints_array  # noqa: E402
from drone_lab.survey_io import read_trajectory_csv  # noqa: E402
from drone_lab.terrain import generate_terrain_mesh, terrain_area, terrain_height_range  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "survey_map.py"


class _FakeTerm:
    """What survey_map.py reads of SurveyCarrotCommand, moved by the same carrot functions."""

    def __init__(self, cfg, num_envs: int, terrain_cfg, vertices):
        self.cfg = cfg
        self.area = terrain_area(terrain_cfg)
        self.terrain_z_min, self.terrain_z_max = terrain_height_range(vertices, self.area, cfg.spacing)
        self.flight_altitude = self.terrain_z_max + cfg.altitude
        self.waypoints = build_env_paths(
            cfg.pattern,
            num_envs,
            self.area,
            cfg.spacing,
            self.flight_altitude,
            waypoints=waypoints_array(cfg.waypoints, self.flight_altitude) if cfg.waypoints else None,
            direction=cfg.direction,
            turn=cfg.turn,
        )
        self.path_points, self.path_arclength, self.path_length = pad_paths(self.waypoints, cfg.path_resolution)
        self.s = torch.zeros(num_envs)
        self.carrot_w = self.path_points[:, 0].clone()
        self.segment_index = torch.zeros(num_envs, dtype=torch.long)
        self.gate = torch.ones(num_envs)
        self.done = torch.zeros(num_envs, dtype=torch.bool)

    @property
    def progress(self):
        return self.s / self.path_length.clamp(min=1e-6)

    def update(self, pos, dt: float):
        path, cfg = (self.path_points, self.path_arclength), self.cfg
        self.s, self.carrot_w, self.gate = advance_carrot(
            self.s, *path, pos, cfg.speed, dt, cfg.max_lead, cfg.slow_lead
        )
        _, self.segment_index = interpolate_path(*path, self.s)
        self.done |= self.s >= self.path_length - 1e-4


class _FakeEnv:
    """The parts of the environment that survey_map.py uses; every step takes the drone half the way to the carrot."""

    def __init__(self, env_cfg):
        terrain_cfg = env_cfg.scene.terrain.terrain_generator
        mesh = generate_terrain_mesh(terrain_cfg)
        self.unwrapped = self
        self.device = "cpu"
        self.num_envs = env_cfg.scene.num_envs
        self.step_dt = env_cfg.sim.dt * env_cfg.decimation
        self.term = _FakeTerm(env_cfg.commands.survey_target, self.num_envs, terrain_cfg, mesh[0])
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)
        self.closed = False
        self.sim = fake_sim(visualizers=[fake_visualizer()])
        self._terrain = MeshHeightQuery(*mesh)
        self._pos = self.term.path_points[:, 0].clone()
        self._vel = torch.zeros(self.num_envs, 3)
        self._publish()

    def _publish(self):
        """Put the state and the ray hits where the script looks for them; Isaac Lab's arrays have a ``.torch``."""

        def array(value):
            return SimpleNamespace(torch=value.clone())

        offsets = grid_offsets()
        xy = (self._pos[:, None, :2].numpy() + offsets[None]).reshape(-1, 2).astype(np.float32)
        hits = np.column_stack([xy, self._terrain(xy)]).reshape(self.num_envs, -1, 3)
        robot = SimpleNamespace(
            root_pos_w=array(self._pos),
            root_quat_w=array(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(self.num_envs, 1)),
            root_lin_vel_w=array(self._vel),
            root_ang_vel_b=array(torch.zeros(self.num_envs, 3)),
        )
        rays = SimpleNamespace(ray_hits_w=array(torch.as_tensor(hits, dtype=torch.float32)))
        self.scene = _FakeScene(robot=SimpleNamespace(data=robot))
        self.scene.sensors = {"mapping_scanner": SimpleNamespace(data=rays, num_rays=len(offsets))}

    def _obs(self):
        return {"policy": torch.cat([self._pos - self.term.carrot_w, torch.zeros(self.num_envs, 14)], dim=1)}

    def reset(self):
        return self._obs(), {}

    def step(self, actions):
        pos = self._pos + 0.5 * (self.term.carrot_w - self._pos)
        self._vel = (pos - self._pos) / self.step_dt
        self._pos = pos
        self.term.update(self._pos, self.step_dt)  # after the drone moved, as in the real environment
        self._publish()
        no = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._obs(), torch.zeros(self.num_envs), no, no.clone(), {}

    def close(self):
        self.closed = True


class _FakeScene(dict):
    """``scene["robot"]`` and ``scene.sensors``."""


@pytest.fixture
def survey_map(monkeypatch):
    """Runs the script: ``survey_map(*options, fail_at=N, error=...)`` raises the error in policy step N."""

    def run(*options, fail_at: int | None = None, error: BaseException | None = None) -> list[_FakeEnv]:
        monkeypatch.setattr("sys.argv", ["survey_map.py", "--checkpoint", "fake.pt", *map(str, options)])
        spec = importlib.util.spec_from_file_location("survey_map_offline", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        envs, calls = [], []

        def policy(obs):
            if len(calls) == fail_at:
                raise error
            calls.append(1)
            return torch.zeros(len(obs), 4)

        def make(task, cfg):
            envs.append(_FakeEnv(cfg))
            return envs[-1]

        monkeypatch.setattr(script, "launch_simulation", lambda env_cfg, args: contextlib.nullcontext())
        monkeypatch.setattr(script, "load_policy", lambda checkpoint, env, device, task: (policy, "fake"))
        monkeypatch.setattr(gymnasium, "make", make)
        monkeypatch.setattr(survey_mdp, "terrain_mesh_from_stage", lambda prim_path: None)
        script.main()
        return envs

    return run


def _summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text())


def test_full_flight_saves_run_with_centred_grid_and_sensor_error(survey_map, tmp_path):
    envs = survey_map("--max_time", 30, "--no_plots", "--out", tmp_path)
    assert envs[0].closed
    s = _summary(tmp_path)
    assert s["interrupted"] is None and s["sim_time_s"] == 30.0 and s["ground_truth_source"] == "terrain_generator"
    grid = json.loads((tmp_path / "map_meta.json").read_text())["grid"]
    assert np.isclose(grid["x_min"], -20.125) and grid["nx"] == 161  # GridSpec.for_survey
    assert s["map"]["error_area_at_hits"]["rmse"] < 1e-5  # the stand-in rays are exact
    assert s["map"]["coverage_area"] > 0.05
    assert len(read_trajectory_csv(tmp_path / "trajectory.csv")["x"]) == 300
    assert "PARTIAL RUN" not in (tmp_path / "summary.txt").read_text()


def test_ctrl_c_saves_partial_run_then_reraises(survey_map, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        survey_map("--out", tmp_path, fail_at=50, error=KeyboardInterrupt())
    s = _summary(tmp_path)
    assert s["interrupted"] == "stopped with Ctrl+C" and np.isclose(s["sim_time_s"], 5.0)
    assert len(read_trajectory_csv(tmp_path / "trajectory.csv")["x"]) == 50
    assert "PARTIAL RUN" in (tmp_path / "summary.txt").read_text()
    for name in ("elevation_map.npy", "ground_truth.npy", "hits.npy", "map_with_trajectory.png", "map_error.png"):
        assert (tmp_path / name).exists(), name


def test_error_saves_partial_run_then_reraises(survey_map, tmp_path):
    with pytest.raises(RuntimeError, match="simulated PhysX failure"):
        survey_map("--no_plots", "--out", tmp_path, fail_at=20, error=RuntimeError("simulated PhysX failure"))
    assert _summary(tmp_path)["interrupted"].startswith("flight loop error: RuntimeError")
    assert len(read_trajectory_csv(tmp_path / "trajectory.csv")["x"]) == 20


def test_error_before_the_first_step_saves_nothing(survey_map, tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        survey_map("--no_plots", "--out", tmp_path, fail_at=0, error=RuntimeError("boom"))
    assert not (tmp_path / "summary.json").exists()


def test_settle_holds_the_carrot_at_the_start(survey_map, tmp_path):
    envs = survey_map("--max_time", 5, "--settle", 2, "--no_plots", "--out", tmp_path)
    flown = read_trajectory_csv(tmp_path / "trajectory.csv")
    held = flown["time"] < 2.0 + 1e-6  # a row is logged after its step, so these are t = 0.1 to 2.0
    assert held.sum() == 20 and np.all(flown["path_s"][held] == 0.0)
    assert np.all(flown["path_s"][~held] > 0.0) and np.isclose(flown["path_s"][-1], 3.0, atol=0.05)
    s = _summary(tmp_path)
    assert np.isclose(s["settle_s"], 2.0) and s["commanded_speed_mps"] == 1.0
    assert envs[0].term.cfg.speed == 1.0
    assert "hover at the start" in (tmp_path / "summary.txt").read_text()


def test_ctrl_c_during_the_settle_keeps_the_commanded_speed(survey_map, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        survey_map("--settle", 2, "--no_plots", "--out", tmp_path, fail_at=5, error=KeyboardInterrupt())
    assert _summary(tmp_path)["commanded_speed_mps"] == 1.0


def test_settle_zero_starts_the_carrot_at_once(survey_map, tmp_path):
    survey_map("--max_time", 1, "--settle", 0, "--no_plots", "--out", tmp_path)
    assert read_trajectory_csv(tmp_path / "trajectory.csv")["path_s"][0] > 0.0
    assert "hover" not in (tmp_path / "summary.txt").read_text()


def test_the_video_starts_with_the_carrot_and_takes_every_nth_step(survey_map, tmp_path, monkeypatch):
    writer = FakeWriter()
    monkeypatch.setattr(drone_lab.video, "open_mp4_writer", lambda path, fps: writer)
    options = ("--max_time", 5, "--settle", 2, "--no_plots", "--out", tmp_path)
    survey_map("--video", "--video_stride", 3, *options)
    assert len(writer.frames) == 10 and writer.closed  # steps 20, 23, ... 47 of 50
    s = _summary(tmp_path)
    assert (s["video_fps"], s["video_speedup"]) == (30, 9.0)


def test_waypoints_option(survey_map, tmp_path, capsys):
    """A waypoint file sets the pattern, and next to another pattern it is an error."""
    waypoints = tmp_path / "wp.csv"
    waypoints.write_text("x,y\n-10,-10\n10,-10\n10,10\n")
    with pytest.raises(SystemExit, match="--waypoints needs --pattern waypoints"):
        survey_map("--waypoints", waypoints, "--pattern", "lawnmower", "--print_config")
    survey_map("--waypoints", waypoints, "--print_config")
    assert "survey: waypoints" in capsys.readouterr().out
