"""``scripts/sar_mission.py`` without Isaac Sim: the real task config, site, plan and carrot, a stand-in simulator."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gymnasium = pytest.importorskip("gymnasium")
pytest.importorskip("isaaclab.app")
pytest.importorskip("isaaclab_tasks")

import drone_lab.video
from drone_lab.sar.mission import TOUCHDOWN_HEIGHT
from drone_lab.tasks.survey.mdp import commands

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "sim" / "scripts" / "sar_mission.py"
_MISSIONS = []  # site 0 and the plan over it, for all flights here: generating the site takes seconds


def _array(value) -> SimpleNamespace:
    """Isaac Lab's arrays have a ``.torch``."""
    return SimpleNamespace(torch=value)


class _FakeScene(dict):
    """``scene["robot"]``, ``scene.sensors`` and ``scene.env_origins``."""


class _FakeEnv:
    """The parts of the environment that sar_mission.py uses. Every step takes the drone 60 % of the way to the carrot.

    It flips over in step ``flip_at``, touches something in step ``hit_at`` and raises ``error`` in step ``fail_at``.
    With ``lands`` it touches the pad at the end.
    """

    def __init__(self, env_cfg, flip_at=None, hit_at=None, fail_at=None, error=None, lands=True):
        self.flip_at, self.hit_at, self.fail_at, self.error, self.lands = flip_at, hit_at, fail_at, error, lands
        self.cfg, self.unwrapped, self.num_envs, self.device = env_cfg, self, 1, "cpu"
        self.step_dt = env_cfg.sim.dt * env_cfg.decimation
        self.steps_done = 0
        self.closed = False
        self.action_manager = SimpleNamespace(total_action_dim=4)
        self.viewer = _FakeVisualizer()
        markers = SimpleNamespace(clear_debug_vis_callback=lambda term: None, dispatch_callbacks=lambda: None)
        self.sim = SimpleNamespace(
            vis_marker_registry=markers, visualizers=[self.viewer], is_rendering=False, forward=lambda: None
        )

        waypoints = torch.tensor(env_cfg.commands.survey_target.waypoints)
        self.pad_z = float(waypoints[-1, 2]) - TOUCHDOWN_HEIGHT
        self.robot = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=_array(waypoints[:1].clone()),
                root_quat_w=_array(torch.tensor([[0.0, 0.0, 0.0, 1.0]])),
                root_lin_vel_w=_array(torch.zeros(1, 3)),
                root_ang_vel_w=_array(torch.zeros(1, 3)),
            )
        )
        pose = {"pos_w": self.robot.data.root_pos_w, "quat_w_ros": _array(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))}
        images = {
            "rgb": _array(torch.full((1, 6, 8, 3), 90, dtype=torch.uint8)),
            "distance_to_image_plane": _array(torch.full((1, 6, 8, 1), 7.0)),
        }
        self.camera = SimpleNamespace(
            data=SimpleNamespace(output=images, intrinsic_matrices=_array(torch.eye(3)[None]), info={}, **pose),
            frame=torch.zeros(1, dtype=torch.long),
        )
        self.forces = _array(torch.zeros(1, 3, 1, 3))
        hits = SimpleNamespace(ray_hits_w=_array(torch.zeros(1, 25, 3)), pos_w=self.robot.data.root_pos_w)
        self.scene = _FakeScene(robot=self.robot)
        self.scene.env_origins = torch.zeros(1, 3)
        self.scene.sensors = {
            "mapping_scanner": SimpleNamespace(data=hits, num_rays=25),
            "sar_camera": self.camera,
            "contact_forces": SimpleNamespace(data=SimpleNamespace(net_normal_forces_w_history=self.forces)),
        }
        self.term = commands.SurveyCarrotCommand(env_cfg.commands.survey_target, self)
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)

    def _obs(self):
        return {"policy": torch.zeros(1, 17)}

    def reset(self):
        self.term.reset()
        return self._obs(), {}

    def step(self, actions):
        if self.steps_done == self.fail_at:
            raise self.error
        data = self.robot.data
        step = 0.6 * (self.term.carrot_w - data.root_pos_w.torch)
        data.root_pos_w.torch = data.root_pos_w.torch + step
        data.root_lin_vel_w.torch = step / self.step_dt
        on_the_pad = self.lands and float(data.root_pos_w.torch[0, 2]) < self.pad_z + 0.08
        force = 30.0 if self.steps_done == self.hit_at else 9.0 * on_the_pad
        self.forces.torch = torch.full((1, 3, 1, 3), force)
        flipped = self.steps_done == self.flip_at
        if flipped:  # the real environment has reset itself, and the carrot with it, before step() returns
            self.term.reset(torch.tensor([0]))
        self.term.compute(self.step_dt)
        self.camera.frame += 1
        self.steps_done += 1
        return self._obs(), torch.zeros(1), torch.tensor([flipped]), torch.tensor([False]), {}

    def close(self):
        self.closed = True


class _FakeVisualizer:
    """The window that the video is recorded from."""

    cfg = SimpleNamespace(visualizer_type="kit")

    def supports_markers(self):
        return True

    def render_rgb_array(self):
        return np.ones((4, 6, 3), np.uint8)


class _FullDisk:
    """An MP4 writer that has room for ``n_frames``."""

    def __init__(self, n_frames: int):
        self.room = n_frames

    def append_data(self, frame):
        if self.room == 0:
            raise OSError(28, "No space left on device")
        self.room -= 1

    def close(self):
        raise OSError(28, "No space left on device")


@pytest.fixture
def fly(monkeypatch, tmp_path):
    """Runs the script with its results in ``tmp_path/run``: ``fly(*options, **what_happens)``, see :class:`_FakeEnv`.
    Returns the content of ``mission.json``."""
    policy = tmp_path / "policy.pt"
    torch.jit.script(torch.nn.Linear(17, 4)).save(str(policy))
    monkeypatch.setattr(commands, "terrain_mesh_from_stage", lambda prim_path: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def run(*options: str, **what_happens) -> dict:
        if "--gcs" not in options:
            options = ("--no_gcs", *options)
        argv = ["sar_mission.py", "--checkpoint", str(policy), "--out", str(tmp_path / "run"), *options]
        monkeypatch.setattr("sys.argv", argv)
        spec = importlib.util.spec_from_file_location("sar_mission_offline", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, script)  # where its dataclasses look up their types
        spec.loader.exec_module(script)
        prepare, envs = script.prepare_mission, []

        def prepare_once(env_cfg):
            if not _MISSIONS:
                _MISSIONS.append(prepare(env_cfg))
            return _MISSIONS[0]

        def make(task, cfg):
            envs.append(_FakeEnv(cfg, **what_happens))
            return envs[-1]

        monkeypatch.setattr(script, "prepare_mission", prepare_once)
        monkeypatch.setattr(script, "launch_simulation", lambda env_cfg, args: contextlib.nullcontext())
        monkeypatch.setattr(script, "gpu_memory_mib", lambda: 0)
        monkeypatch.setattr(script, "setup_viewer", lambda base, mission: script.Viewer(base.viewer, None, None))
        monkeypatch.setattr(gymnasium, "make", make)
        script.main()
        assert envs[0].closed
        return _summary(tmp_path)

    return run


def _summary(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "run" / "mission.json").read_text())


def _rows(tmp_path: Path, name: str = "trajectory.csv") -> list[dict]:
    with open(tmp_path / "run" / name, newline="") as fh:
        return list(csv.DictReader(fh))


def test_a_whole_mission_ends_a_second_after_the_touchdown(fly, tmp_path):
    m = fly()
    touchdown = m["stats"]["touchdown_t"]
    assert m["outcome"] == "landed" and m["stats"]["progress_pct"] == 100.0
    assert 250.0 < touchdown < 350.0 and np.isclose(m["sim_time_s"], touchdown + 1.0)
    rows = _rows(tmp_path)
    assert len(rows) == round(m["sim_time_s"] / 0.1)
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    assert phases == ["takeoff", "transit", "survey", "return", "descent", "touchdown", "landed"]
    assert m["stats"]["closest_approach"]["closest_m"] > 1.0
    assert (tmp_path / "run" / "ground_truth.json").exists()


def test_a_drone_that_never_touches_the_pad_ends_the_mission_too(fly):
    m = fly(lands=False)
    assert m["outcome"] == "complete" and m["stats"]["touchdown_t"] is None and m["stats"]["progress_pct"] == 100.0


def test_a_crash_is_recorded_where_it_happened(fly, tmp_path):
    collision = fly(hit_at=300)
    assert len(_rows(tmp_path)) == 300  # without the step of the crash
    flip = fly(flip_at=300)  # the carrot is back at the start when the script sees it
    assert len(_rows(tmp_path)) == 300
    for m in (collision, flip):
        assert m["outcome"] == "crashed" and m["sim_time_s"] == 30.1 and m["stats"]["touchdown_t"] is None
        assert 5.0 < m["stats"]["progress_pct"] < 15.0
    assert abs(flip["stats"]["progress_pct"] - collision["stats"]["progress_pct"]) <= 0.1


def test_max_time_ends_the_mission(fly, tmp_path):
    assert fly("--max_time", "20")["outcome"] == "timeout"
    assert len(_rows(tmp_path)) == 200


def test_ctrl_c_saves_the_mission(fly, tmp_path):
    assert fly(fail_at=100, error=KeyboardInterrupt())["outcome"] == "aborted"
    assert len(_rows(tmp_path)) == 100


def test_an_error_in_flight_saves_the_mission_and_tells_the_ground_station(fly, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "gcs")
    from drone_gcs.link import Receiver

    with Receiver(f"unix:{tmp_path}/gcs.sock") as station:
        with pytest.raises(RuntimeError, match="simulated PhysX failure"):
            fly("--gcs", station.address_str, fail_at=100, error=RuntimeError("simulated PhysX failure"))
        deadline = time.monotonic() + 5.0
        while not station.counts["END"] and time.monotonic() < deadline:
            time.sleep(0.01)
        messages = station.drain()
    m = _summary(tmp_path)
    assert m["outcome"] == "aborted" and m["sim_time_s"] == 10.0 and len(_rows(tmp_path)) == 100
    assert station.counts["TELEMETRY"] == station.counts["SCAN"] == m["camera_frames_sent"] == 100
    assert 0 < station.counts["CAMERA"] <= 100  # the link drops old images when it falls behind
    assert messages[-1].type == "END"  # without it the station would wait forever
    assert messages[-1].fields["reason"] == "aborted" and messages[-1].fields["stats"] == m["stats"]


def test_a_full_disk_costs_the_video_and_not_the_flight(fly, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(drone_lab.video, "open_mp4_writer", lambda path, fps: _FullDisk(50))
    m = fly("--video", "--max_time", "20")
    assert m["outcome"] == "timeout" and len(_rows(tmp_path)) == 200
    assert len(_rows(tmp_path, "mission_frames.csv")) == 50  # one row per frame that is in the file
    assert "No space left on device" in capsys.readouterr().out
