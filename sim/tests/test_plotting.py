"""The files and figures of a small made-up survey."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import image

from _heightfield import heightfield_mesh
from drone_lab.mapping import ElevationMapper, GridSpec, MeshHeightQuery, grid_offsets
from drone_lab.paths import Area, lawnmower, resample_polyline
from drone_lab.plotting import DARK, LIGHT, PLOT_FILES, _no_hit_cells, _outline_cells, make_all_plots
from drone_lab.survey_io import TrajectoryRecorder, finish_run, load_run

AREA = Area(-6.0, 6.0, -6.0, 6.0)
PLOT_SURVEY = Path(__file__).resolve().parents[1] / "scripts" / "plot_survey.py"


def _terrain(x, y):
    """Waves with one block on them."""
    return 0.8 * np.sin(x / 2.0) + 1.5 * ((np.abs(x - 2) < 1.5) & (np.abs(y + 2) < 1.0))


def _make_run(run_dir: Path, spacing: float) -> Path:
    """Fly a lawnmower 5 cm beside its path. The rays see 4 m wide, so a larger ``spacing`` leaves strips unseen."""
    mesh = heightfield_mesh(_terrain, half=9.0, step=0.1)
    terrain = MeshHeightQuery(*mesh)
    plan = lawnmower(AREA, spacing, 4.0)
    path, _ = resample_polyline(plan, 0.15)
    recorder = TrajectoryRecorder()
    mapper = ElevationMapper(GridSpec.for_survey(AREA, 0.25))
    for step, (x, y, z) in enumerate(path):
        rays = [x, y] + grid_offsets(4.0)
        mapper.add(np.column_stack([rays, terrain(rays)]))
        recorder.record(
            step=step,
            time=0.1 * (step + 1),
            env=0,
            x=x,
            y=y + 0.05,
            z=z,
            speed=1.5,
            carrot_dist=0.6,
            progress=step / (len(path) - 1),
            obs_dx=0.1,
            obs_dy=0.0,
            obs_dz=0.0,
        )
    finish_run(
        run_dir,
        recorder=recorder,
        planned=[plan],
        area=AREA,
        mapper=mapper,
        reducer="median",
        hits=[],
        mesh=mesh,
        commanded_speed=1.5,
        crashed=[False],
        meta={"source": "test"},
        extra={"pattern": "lawnmower", "flight_z_m": 4.0, "max_lead_m": 1.0},
    )
    return run_dir


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    return _make_run(tmp_path_factory.mktemp("full"), spacing=3.0)


@pytest.fixture(scope="module")
def run_with_holes(tmp_path_factory):
    return _make_run(tmp_path_factory.mktemp("holes"), spacing=6.0)


def test_run_roundtrip_and_summary(full_run):
    run = load_run(full_run)
    assert run.grid.shape == run.elevation.shape == run.ground_truth.shape
    assert run.env_ids() == [0] and len(run.planned) == 1
    s = json.loads((full_run / "summary.json").read_text())
    assert s["map"]["coverage_area"] > 0.99
    assert s["map"]["error_area_smooth"]["rmse"] < 0.05
    assert s["map"]["error_area_at_hits"]["rmse"] < 1e-5  # exact rays, so no sensor error
    assert abs(s["tracking"]["cross_track_mean_m"] - 0.05) < 0.01
    text = (full_run / "summary.txt").read_text()
    assert "coverage of area" in text and "map error (sensor)" in text and "PARTIAL RUN" not in text


@pytest.mark.parametrize("theme", [LIGHT, DARK], ids=["light", "dark"])
def test_coverage_holes_are_outlined(full_run, run_with_holes, theme):
    assert not _no_hit_cells(load_run(full_run)).any()
    run = load_run(run_with_holes)
    holes = _no_hit_cells(run)
    assert 0.2 < holes.mean() < 0.5
    fig, ax = plt.subplots()
    assert _outline_cells(ax, holes, run.grid, theme) and len(ax.collections) == 1
    assert not _outline_cells(ax, np.zeros_like(holes), run.grid, theme) and len(ax.collections) == 1
    plt.close(fig)
    assert len(make_all_plots(run_with_holes, theme=theme.name)) == 4


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_plots_written_and_not_blank(full_run, theme):
    paths = make_all_plots(full_run, theme=theme)
    assert len(paths) == len(PLOT_FILES)
    for p in paths:
        assert p.stat().st_size > 20_000, p
        img = image.imread(p)
        assert img.shape[0] > 600 and img.shape[1] > 800 and float(img[..., :3].std()) > 0.02, p


def test_plot_survey_cli(tmp_path):
    spec = importlib.util.spec_from_file_location("plot_survey", PLOT_SURVEY)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    run_dir = _make_run(tmp_path / "run", spacing=3.0)
    (run_dir / "summary.txt").unlink()
    assert script.main([str(run_dir)]) == 0
    assert (run_dir / "map_with_trajectory.png").exists() and (run_dir / "summary.txt").exists()
