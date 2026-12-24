"""The numbers of a survey: how much of the area was seen, how wrong the map is, how well the path was followed."""

from __future__ import annotations

import numpy as np

from .mapping import GridSpec
from .paths import Area, distance_to_polyline, polyline_length

STEP_THRESHOLD = 0.2  # cells with more than this between lowest and highest point hold a step or a wall [m]


def map_error_stats(estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Error of a height map [m] over the cells that both maps have; all None when there is no such cell."""
    est = np.asarray(estimate, dtype=np.float64)
    gt = np.asarray(truth, dtype=np.float64)
    valid = np.isfinite(est) & np.isfinite(gt)
    if mask is not None:
        valid &= mask
    if not valid.any():
        return {"rmse": None, "mae": None, "max_abs": None, "p95_abs": None, "bias": None, "n_cells": 0}
    err = est[valid] - gt[valid]
    abs_err = np.abs(err)
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(abs_err)),
        "max_abs": float(np.max(abs_err)),
        "p95_abs": float(np.percentile(abs_err, 95)),
        "bias": float(np.mean(err)),
        "n_cells": len(err),
    }


def coverage_fraction(count: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Fraction of the cells, or of those in ``mask``, that at least one ray hit."""
    hit = count > 0
    if mask is not None:
        hit = hit[mask]
    return float(hit.mean()) if hit.size else 0.0  # a cell can be larger than the area


def survey_map_metrics(
    elevation: np.ndarray,
    count: np.ndarray,
    gt: np.ndarray,
    gt_range: np.ndarray,
    grid: GridSpec,
    area: Area,
    truth_at_hits: np.ndarray | None = None,
) -> dict:
    """Coverage and map error, over the area and over its cells without a step or wall in them.

    ``error_area_at_hits`` compares with the terrain under the rays themselves (``truth_at_hits_map``).
    """
    in_area = grid.area_mask(area)
    smooth = in_area & np.isfinite(gt_range) & (gt_range <= STEP_THRESHOLD)
    return {
        "coverage_area": coverage_fraction(count, in_area),
        "coverage_grid": coverage_fraction(count),
        "error_area": map_error_stats(elevation, gt, in_area),
        "error_area_at_hits": None if truth_at_hits is None else map_error_stats(elevation, truth_at_hits, in_area),
        "error_area_smooth": map_error_stats(elevation, gt, smooth),
        "smooth_cell_fraction": float(smooth.sum() / max(1, in_area.sum())),
        "step_threshold_m": STEP_THRESHOLD,
    }


def tracking_stats(trajectory: np.ndarray, planned: np.ndarray) -> dict:
    """Distance of the flown points to the planned path [m]: horizontally (cross-track) and in 3D."""
    cross, _ = distance_to_polyline(trajectory, planned, planar=True)
    dist, _ = distance_to_polyline(trajectory, planned)
    return {
        "cross_track_mean": float(cross.mean()),
        "cross_track_rms": float(np.sqrt(np.mean(cross**2))),
        "cross_track_p95": float(np.percentile(cross, 95)),
        "cross_track_max": float(cross.max()),
        "distance3d_mean": float(dist.mean()),
        "distance3d_rms": float(np.sqrt(np.mean(dist**2))),
        "distance3d_max": float(dist.max()),
    }


def _drone_summary(rows: dict[str, np.ndarray], plan: np.ndarray, env: int, crashed: bool) -> dict:
    """The numbers of one drone from its rows of the trajectory."""

    def stat(reduce, column: str) -> float | None:
        values = rows[column]
        return float(reduce(values)) if np.isfinite(values).any() else None

    position = np.column_stack([rows["x"], rows["y"], rows["z"]])
    steps = np.linalg.norm(np.diff(position, axis=0), axis=1)
    observed = np.column_stack([rows["obs_dx"], rows["obs_dy"], rows["obs_dz"]])
    return {
        "env": env,
        "duration_s": float(rows["time"][-1] - rows["time"][0]),
        "samples": len(position),
        "path_length_planned_m": polyline_length(plan),
        "path_length_flown_m": float(steps.sum()),
        "completion": float(np.nanmax(rows["progress"])),
        "crashed": bool(crashed),
        "speed_mean": stat(np.nanmean, "speed"),
        "speed_max": stat(np.nanmax, "speed"),
        "agl_min": stat(np.nanmin, "agl"),
        "agl_mean": stat(np.nanmean, "agl"),
        "carrot_dist_mean": stat(np.nanmean, "carrot_dist"),
        "carrot_dist_max": stat(np.nanmax, "carrot_dist"),
        "obs_offset_clamped_fraction": float(np.mean(np.linalg.norm(observed, axis=1) > 0.999)),
        **tracking_stats(position, plan),
    }


def compute_summary(
    trajectory: dict[str, np.ndarray],
    planned: list[np.ndarray],
    *,
    grid: GridSpec,
    area: Area,
    elevation: np.ndarray,
    count: np.ndarray,
    ground_truth: np.ndarray,
    ground_truth_range: np.ndarray,
    ground_truth_at_hits: np.ndarray,
    commanded_speed: float,
    crashed: list[bool] | None = None,
    extra: dict | None = None,
) -> dict:
    """Everything that goes into ``summary.json``; ``extra`` is added at the top level."""
    drones, cross_track = [], []
    for env in sorted({int(e) for e in trajectory["env"]}):
        rows = {name: column[trajectory["env"] == env] for name, column in trajectory.items()}
        drones.append(_drone_summary(rows, planned[env], env, crashed[env] if crashed else False))
        cross_track.append(distance_to_polyline(np.column_stack([rows["x"], rows["y"]]), planned[env], planar=True)[0])
    tracking = {}
    if drones:
        cross = np.concatenate(cross_track)
        tracking = {
            "cross_track_mean_m": float(cross.mean()),
            "cross_track_rms_m": float(np.sqrt(np.mean(cross**2))),
            "cross_track_p95_m": float(np.percentile(cross, 95)),
            "cross_track_max_m": float(cross.max()),
            "carrot_dist_mean_m": float(np.nanmean(trajectory["carrot_dist"])),
            "carrot_dist_max_m": float(np.nanmax(trajectory["carrot_dist"])),
        }
    return {
        "num_drones": len(drones),
        "commanded_speed_mps": commanded_speed,
        "area": list(area.as_tuple()),
        "map": {
            "resolution_m": grid.resolution,
            "shape": list(grid.shape),
            **survey_map_metrics(
                elevation, count, ground_truth, ground_truth_range, grid, area, truth_at_hits=ground_truth_at_hits
            ),
            "hits_total": int(count.sum()),
        },
        "flight": {
            "duration_s": max((d["duration_s"] for d in drones), default=0.0),
            "path_length_flown_m": sum(d["path_length_flown_m"] for d in drones),
            "path_length_planned_m": sum(d["path_length_planned_m"] for d in drones),
            "completion_min": min((d["completion"] for d in drones), default=0.0),
            "any_crash": any(d["crashed"] for d in drones),
        },
        "tracking": tracking,
        "per_drone": drones,
        **(extra or {}),
    }


def _num(value: float | None, unit: str, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{round(float(value), digits) + 0.0:.{digits}f}{unit}"  # + 0.0 turns -0.000 into 0.000


def format_summary(summary: dict) -> str:
    """The text of ``summary.txt``. Summaries of older runs do not have every key."""
    flight, tracking, survey_map = summary["flight"], summary["tracking"], summary["map"]
    error, smooth = survey_map["error_area"], survey_map["error_area_smooth"]
    at_hits = survey_map.get("error_area_at_hits")

    lines = [f"Survey summary ({summary.get('source', 'run')})"]
    if summary.get("interrupted"):
        lines.append(f"  PARTIAL RUN        : {summary['interrupted']} (data up to the interruption)")
    if summary.get("time_limit_reached"):
        lines.append(
            f"  TIME LIMIT         : stopped at {_num(summary['max_time_s'], ' s', 0)} of sim time "
            "(--max_time) before every drone reached the end of its path"
        )
    settle = ""
    if summary.get("settle_s"):
        settle = f" (incl. {_num(summary['settle_s'], ' s', 1)} hover at the start, --settle)"
    lines += [
        f"  pattern            : {summary.get('pattern', 'n/a')}, {summary['num_drones']} drone(s)",
        f"  flight altitude    : {_num(summary.get('flight_z_m'), ' m')} (terrain max "
        f"{_num(summary.get('terrain_z_max_m'), ' m')} + clearance {_num(summary.get('altitude_clearance_m'), ' m')})",
        f"  duration           : {_num(flight['duration_s'], ' s', 1)}{settle}",
    ]
    if summary.get("real_time_factor") is not None:  # only flights in the simulator
        lines.append(
            f"  sim / wall time    : {_num(summary['sim_time_s'], ' s', 1)} / {_num(summary['wall_time_s'], ' s', 1)} "
            f"({_num(summary['real_time_factor'], 'x', 1)} real time, flight loop only)"
        )
    lines += [
        f"  path planned/flown : {_num(flight['path_length_planned_m'], ' m', 1)} / "
        f"{_num(flight['path_length_flown_m'], ' m', 1)}",
        f"  completion (min)   : {_num(100 * flight['completion_min'], ' %', 1)}"
        f"   crashed: {'yes' if flight['any_crash'] else 'no'}",
        f"  coverage of area   : {_num(100 * survey_map['coverage_area'], ' %', 1)}"
        f"   ({_num(survey_map['resolution_m'], ' m')} cells, {survey_map['hits_total']:,} hits)",
        f"  map error          : RMSE {_num(error['rmse'], ' m', 3)}, MAE {_num(error['mae'], ' m', 3)}, "
        f"max {_num(error['max_abs'], ' m')}, bias {_num(error['bias'], ' m', 3)}",
        f"  map error (smooth) : RMSE {_num(smooth['rmse'], ' m', 3)} on "
        f"{_num(100 * survey_map['smooth_cell_fraction'], ' %', 0)} of the cells (no step/wall inside the cell)",
    ]
    if at_hits:
        lines.append(
            f"  map error (sensor) : RMSE {_num(at_hits['rmse'], ' m', 3)}, "
            f"bias {_num(at_hits['bias'], ' m', 3)} (vs the true terrain under the same rays)"
        )
    lines += [
        f"  cross-track error  : mean {_num(tracking.get('cross_track_mean_m'), ' m')}, "
        f"RMS {_num(tracking.get('cross_track_rms_m'), ' m')}, max {_num(tracking.get('cross_track_max_m'), ' m')}",
        f"  drone-carrot dist  : mean {_num(tracking.get('carrot_dist_mean_m'), ' m')}, "
        f"max {_num(tracking.get('carrot_dist_max_m'), ' m')}",
    ]
    return "\n".join(lines) + "\n"
