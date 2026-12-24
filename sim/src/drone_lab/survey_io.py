"""The run folder of a survey (``runs/<name>/``): record a flight, write its files, read them back.

``elevation_map.npy``, ``hit_count.npy``, ``ground_truth.npy`` and ``ground_truth_range.npy`` hold one value per map
cell, ``hits.npy`` some of the ray hits (time, drone, x, y, z), ``map_meta.json`` the grid and the area. The flight is
in ``trajectory.csv``, the plan in ``planned_path.csv``, the results in ``summary.json`` and ``summary.txt``.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .mapping import ElevationMapper, GridSpec, MeshHeightQuery, ground_truth_map, truth_at_hits_map
from .paths import Area, cumulative_length
from .survey_summary import compute_summary, format_summary

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"

# Columns of trajectory.csv, one row per drone and policy step, in SI units and radians. Position, orientation,
# velocity (v) and carrot are in the world frame, the angular velocity (w) in the body frame. path_s is the arclength
# of the carrot, obs_d* the clamped offset to it that the policy saw, gate its speed factor (0 to 1), agl the height
# above ground.
# fmt: off
TRAJECTORY_FIELDS = (
    "step", "time", "env",
    "x", "y", "z", "qx", "qy", "qz", "qw", "roll", "pitch", "yaw",
    "vx", "vy", "vz", "wx", "wy", "wz", "speed",
    "carrot_x", "carrot_y", "carrot_z", "carrot_dist", "path_s", "progress", "path_index",
    "obs_dx", "obs_dy", "obs_dz", "gate", "agl",
)
# fmt: on
_INT_FIELDS = {"step", "env", "path_index"}


def resolve_run_dir(out: str | None, prefix: str) -> Path:
    """Folder for the option ``--out``: a path, a name under ``runs/``, or without it ``runs/<date>_<prefix>``."""
    if out and ("/" in out or out.startswith("~")):
        return Path(out).expanduser().resolve()
    return RUNS_DIR / (out or f"{datetime.now():%Y%m%d_%H%M%S}_{prefix}")


def quat_xyzw_to_euler(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll, pitch, yaw (XYZ convention) [rad] of quaternions (..., 4) in the order x, y, z, w."""
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def columns(names: str, values: np.ndarray) -> dict[str, np.ndarray]:
    """The columns of an (N, K) array by name: ``columns("x y z", position)``."""
    return dict(zip(names.split(), np.transpose(values), strict=True))


class TrajectoryRecorder:
    """Collects the rows of ``trajectory.csv``; columns that are not given become NaN."""

    def __init__(self):
        self._chunks: list[np.ndarray] = []

    def record(self, **values: np.ndarray | float) -> None:
        """Add one row per drone: an array per column, or a number that is the same for all of them."""
        unknown = set(values) - set(TRAJECTORY_FIELDS)
        if unknown:
            raise KeyError(f"Unknown trajectory fields: {sorted(unknown)}")
        arrays = {name: np.asarray(value) for name, value in values.items()}
        rows = np.full((max(a.size for a in arrays.values()), len(TRAJECTORY_FIELDS)), np.nan)
        for name, value in arrays.items():
            rows[:, TRAJECTORY_FIELDS.index(name)] = value
        self._chunks.append(rows)

    def __len__(self) -> int:
        return sum(len(c) for c in self._chunks)

    def as_dict(self) -> dict[str, np.ndarray]:
        """All rows so far, as one array per column."""
        rows = np.concatenate([np.zeros((0, len(TRAJECTORY_FIELDS))), *self._chunks])
        return dict(zip(TRAJECTORY_FIELDS, rows.T, strict=True))


def hit_rows(time: float, env_ids: np.ndarray, hits: np.ndarray, stride: int) -> np.ndarray:
    """Rows of ``hits.npy`` from every ``stride``-th ray; ``hits`` holds equally many rays (x, y, z) per drone."""
    env = np.repeat(env_ids, len(hits) // len(env_ids))[::stride]
    hits = hits[::stride]
    hit = np.all(np.isfinite(hits), axis=1)
    return np.column_stack([np.full(hit.sum(), time), env[hit], hits[hit]]).astype(np.float32)


def _csv_value(name: str, value: float) -> str:
    if not np.isfinite(value):
        return "nan"
    return str(int(value)) if name in _INT_FIELDS else f"{value:.5f}"


def write_trajectory_csv(path: str | Path, trajectory: dict[str, np.ndarray]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(trajectory))
        for row in zip(*trajectory.values(), strict=True):
            writer.writerow([_csv_value(name, value) for name, value in zip(trajectory, row, strict=True)])


def read_trajectory_csv(path: str | Path) -> dict[str, np.ndarray]:
    """``trajectory.csv`` as one float array per column."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(v) for v in r] for r in reader if r]
    return dict(zip(header, np.asarray(rows, dtype=np.float64).reshape(-1, len(header)).T, strict=True))


def write_planned_path_csv(path: str | Path, waypoints: list[np.ndarray]) -> None:
    """Write the planned path of every drone, with the arclength ``s`` at each point."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["env", "index", "x", "y", "z", "s"])
        for env, points in enumerate(waypoints):
            for i, (point, s) in enumerate(zip(points, cumulative_length(points), strict=True)):
                writer.writerow([env, i, *(f"{v:.4f}" for v in (*point, s))])


def read_planned_path_csv(path: str | Path) -> list[np.ndarray]:
    """The planned path (N, 3) of every drone."""
    paths: dict[int, list] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            paths.setdefault(int(row["env"]), []).append([float(row[k]) for k in "xyz"])
    return [np.asarray(points) for points in paths.values()]


@dataclass
class SurveyRun:
    """What the figures need from a run folder."""

    run_dir: Path
    trajectory: dict[str, np.ndarray]
    planned: list[np.ndarray]
    grid: GridSpec
    area: Area
    elevation: np.ndarray
    count: np.ndarray
    ground_truth: np.ndarray
    summary: dict

    def env_ids(self) -> list[int]:
        """The drones that flew."""
        return sorted({int(e) for e in self.trajectory["env"]})

    def env_trajectory(self, env_id: int) -> dict[str, np.ndarray]:
        """The rows of one drone."""
        mask = self.trajectory["env"] == env_id
        return {name: column[mask] for name, column in self.trajectory.items()}


def load_run(run_dir: str | Path) -> SurveyRun:
    run_dir = Path(run_dir).expanduser()
    meta = json.loads((run_dir / "map_meta.json").read_text())
    summary_path = run_dir / "summary.json"
    return SurveyRun(
        run_dir=run_dir,
        trajectory=read_trajectory_csv(run_dir / "trajectory.csv"),
        planned=read_planned_path_csv(run_dir / "planned_path.csv"),
        grid=GridSpec.from_dict(meta["grid"]),
        area=Area(*meta["area"]),
        elevation=np.load(run_dir / "elevation_map.npy"),
        count=np.load(run_dir / "hit_count.npy"),
        ground_truth=np.load(run_dir / "ground_truth.npy"),
        summary=json.loads(summary_path.read_text()) if summary_path.exists() else {},
    )


def save_run(
    run_dir: str | Path,
    *,
    trajectory: dict[str, np.ndarray],
    planned: list[np.ndarray],
    grid: GridSpec,
    area: Area,
    elevation: np.ndarray,
    count: np.ndarray,
    ground_truth: np.ndarray,
    ground_truth_range: np.ndarray,
    hits: np.ndarray,
    meta: dict,
    summary: dict,
) -> None:
    """Write all files of a run; ``meta`` goes into ``map_meta.json``."""
    run_dir = Path(run_dir).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_trajectory_csv(run_dir / "trajectory.csv", trajectory)
    write_planned_path_csv(run_dir / "planned_path.csv", planned)
    np.save(run_dir / "elevation_map.npy", np.asarray(elevation, dtype=np.float32))
    np.save(run_dir / "hit_count.npy", np.asarray(count, dtype=np.int32))
    np.save(run_dir / "ground_truth.npy", np.asarray(ground_truth, dtype=np.float32))
    np.save(run_dir / "ground_truth_range.npy", np.asarray(ground_truth_range, dtype=np.float32))
    np.save(run_dir / "hits.npy", np.asarray(hits, dtype=np.float32))
    meta = {**meta, "grid": grid.to_dict(), "area": list(area.as_tuple())}
    (run_dir / "map_meta.json").write_text(json.dumps(meta, indent=2))
    summary = _jsonable(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "summary.txt").write_text(format_summary(summary))


def _jsonable(value):
    """``value`` with plain Python numbers, and None for NaN and infinity, which JSON does not have."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def finish_run(
    run_dir: Path,
    *,
    recorder: TrajectoryRecorder,
    planned: list[np.ndarray],
    area: Area,
    mapper: ElevationMapper,
    reducer: str,
    hits: list[np.ndarray],
    mesh: tuple[np.ndarray, np.ndarray],
    commanded_speed: float,
    crashed: list[bool],
    meta: dict,
    extra: dict,
) -> None:
    """After a flight: make the map, compare it with the terrain ``mesh`` (vertices, faces) and write the run."""
    grid = mapper.grid
    terrain = MeshHeightQuery(*mesh)
    trajectory = recorder.as_dict()
    trajectory["agl"] = trajectory["z"] - terrain(np.column_stack([trajectory["x"], trajectory["y"]]))
    elevation, count = mapper.finalize(reducer)
    ground_truth, ground_truth_range = ground_truth_map(*mesh, grid, query=terrain)
    summary = compute_summary(
        trajectory,
        planned,
        grid=grid,
        area=area,
        elevation=elevation,
        count=count,
        ground_truth=ground_truth,
        ground_truth_range=ground_truth_range,
        ground_truth_at_hits=truth_at_hits_map(mapper.points(), grid, terrain, reducer),
        commanded_speed=commanded_speed,
        crashed=crashed,
        extra=extra,
    )
    save_run(
        run_dir,
        trajectory=trajectory,
        planned=planned,
        grid=grid,
        area=area,
        elevation=elevation,
        count=count,
        ground_truth=ground_truth,
        ground_truth_range=ground_truth_range,
        hits=np.concatenate([np.zeros((0, 5)), *hits]),
        meta=meta,
        summary=summary,
    )
