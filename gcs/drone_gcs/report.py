"""Mission report: the final maps, the finds, the flown path, ``summary.json`` and ``report.md``."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .dashboard import render_report_map
from .mapping import area_tuple
from .metrics import evaluate_detections, path_length, terrain_error
from .protocol import CAMERA, SCAN, TELEMETRY, jsonable
from .state import GCSState

MATCH_RADIUS = 2.0  # a pin this close to a true object of its class has found it [m]
MAP_PICTURES = {
    "elevation": "final_map_elevation.png",
    "photo": "final_map_photo.png",
    "coverage": "coverage.png",
}
TRAJECTORY_COLUMNS = (
    "drone_id", "t", "x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz",
    "wp_index", "carrot_x", "carrot_y", "carrot_z", "agl",
)  # fmt: skip
DETECTION_COLUMNS = (
    "id", "class", "x", "y", "z", "confidence", "confidence_max", "hits", "first_seen", "last_seen",
    "spread_m", "views", "detection_rate", "confirmed", "gt_id", "err_xy_m", "err_z_m", "drone_id",
)  # fmt: skip


def write_report(
    state: GCSState,
    run_dir: str | Path,
    *,
    video_path: str | Path | None = None,
    extra: dict | None = None,
    warning: str | None = None,
    map_size: int = 1200,
) -> dict:
    """Write the report into ``run_dir``; returns the summary, with the keys of ``extra`` added.

    ``warning`` goes to the top of ``report.md``. ``map_size`` is the side of the map pictures [px].
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    files = _write_maps(state, run_dir, map_size) if state.grid is not None else []

    records = [ob.to_dict() | {"confirmed": state.tracker.is_confirmed(ob)} for ob in state.tracker.objects]
    confirmed = [r for r in records if r["confirmed"]]
    evaluation = _evaluate(confirmed, state.gt_objects) if state.gt_objects is not None else None
    files += _write_detections(run_dir, records, state.gt_objects, evaluation)
    files += _write_timelines(state, run_dir)

    terrain = None
    if state.gt_terrain is not None and state.elevation is not None:
        terrain = terrain_error(state.elevation.mean(), state.gt_terrain.on_grid(state.grid), state.area_mask)
    if video_path is not None:
        files.append(Path(video_path).name)
    files += ["summary.json", "report.md"]
    summary = {
        "run": run_dir.name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **_mission_summary(state),
        **_detection_summary(state, records, evaluation),
        "terrain_error": terrain,
        "drone_stats": state.end_fields.get("stats"),
        "messages": _message_counts(state),
        "video": None if video_path is None else Path(video_path).name,
        "files": files,
        "scorecard": scorecard(state, evaluation, terrain),
        **(extra or {}),
    }
    (run_dir / "summary.json").write_text(json.dumps(jsonable(summary), indent=2))
    (run_dir / "report.md").write_text(report_markdown(summary, confirmed, state.gt_objects, warning))
    return summary


def _write_maps(state: GCSState, run_dir: Path, map_size: int) -> list[str]:
    name = (state.mission or {}).get("name", "survey")
    scanned, photographed = (100 * c for c in state.coverage())
    titles = {
        "elevation": f"Elevation map (mean of ray hits)   {name}   scan coverage {scanned:.1f} %",
        "photo": f"Orthomosaic (camera pixels back-projected)   {name}   photo coverage {photographed:.1f} %",
        "coverage": f"Coverage (ray hits per cell; photo-only cells)   {name}",
    }
    for layer, title in titles.items():
        picture = render_report_map(state, layer, map_size, title=title)
        cv2.imwrite(str(run_dir / MAP_PICTURES[layer]), picture)

    folder = run_dir / "maps"
    folder.mkdir(exist_ok=True)
    np.save(folder / "elevation_mean.npy", state.elevation.mean())
    np.save(folder / "elevation_max.npy", state.elevation.max())
    np.save(folder / "elevation_min.npy", state.elevation.min())
    np.save(folder / "hit_count.npy", state.elevation.count)
    np.save(folder / "photo_filled.npy", state.mosaic.filled)
    cv2.imwrite(str(folder / "photo_rgb.png"), np.ascontiguousarray(state.mosaic.rgb[::-1, :, ::-1]))
    note = "npy arrays are (ny, nx), row 0 = southern edge (y_min); photo_rgb.png is north-up"
    if state.surface is not None and state.surface.n_points:
        np.save(folder / "surface_max.npy", state.surface.max())
        np.save(folder / "surface_mean.npy", state.surface.mean())
        np.save(folder / "surface_count.npy", state.surface.count)
        note += (
            "; surface_*.npy: heights from the camera depth (the terrain and what stands on it) on the "
            "elevation grid, NaN where the camera saw nothing, surface_count = depth points per cell"
        )
    grid = {
        "elevation_grid": state.grid.to_dict(),
        "photo_grid": state.photo_grid.to_dict(),
        "area": list(state.area),
        "note": note,
    }
    (folder / "grid.json").write_text(json.dumps(grid, indent=2))
    return [*MAP_PICTURES.values(), *(f"maps/{p.name}" for p in sorted(folder.iterdir()))]


def _evaluate(confirmed: list[dict], gt_objects: list[dict]) -> dict:
    """Score the confirmed pins and write the matched object and the error into their records."""
    evaluation = evaluate_detections(confirmed, gt_objects, MATCH_RADIUS)
    for m in evaluation["matches"]:
        record = confirmed[m["pred"]]
        record["gt_id"] = gt_objects[m["gt"]].get("id")
        record["err_xy_m"] = round(m["err_xy"], 4)
        record["err_z_m"] = round(m["err_z"], 4)
    return evaluation


def _write_detections(
    run_dir: Path, records: list[dict], gt_objects: list[dict] | None, evaluation: dict | None
) -> list[str]:
    with open(run_dir / "detections.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    content = {
        "frame": "world (local ENU: x east, y north, z up) [m]",
        "objects": records,
        "ground_truth": gt_objects,
        "evaluation": evaluation,
    }
    (run_dir / "detections.json").write_text(json.dumps(jsonable(content), indent=2))
    return ["detections.csv", "detections.json"]


def _write_timelines(state: GCSState, run_dir: Path) -> list[str]:
    def cell(v):
        if not isinstance(v, float):
            return v
        return round(v, 5) if math.isfinite(v) else None

    with open(run_dir / "trajectory.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(TRAJECTORY_COLUMNS)
        writer.writerows([cell(v) for v in row] for row in state.trajectory)
    with open(run_dir / "coverage_timeline.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("t", "elevation_coverage", "photo_coverage", "confirmed_objects"))
        for t, scanned, photographed, n in state.coverage_timeline:
            writer.writerow((round(t, 3), round(scanned, 5), round(photographed, 5), n))
    return ["trajectory.csv", "coverage_timeline.csv"]


def _mission_summary(state: GCSState) -> dict:
    """What was planned, flown and mapped."""
    mission = state.mission or {}
    area = None
    if state.area is not None:
        area = dict(zip(("x_min", "x_max", "y_min", "y_max"), state.area, strict=True))
    path = state.planned_path
    rows = [dict(zip(TRAJECTORY_COLUMNS, row, strict=True)) for row in state.trajectory]
    speeds = [math.hypot(r["vx"], r["vy"]) for r in rows if math.isfinite(r["vx"])]
    heights = [r["agl"] for r in rows if math.isfinite(r["agl"])]
    scanned, photographed = state.coverage()
    return {
        "mission": {
            "name": mission.get("name", "survey"),
            "mission_id": mission.get("mission_id"),
            "seed": mission.get("seed"),
            "terrain_seed": mission.get("terrain_seed"),
            "area": area,
            "area_m2": (area["x_max"] - area["x_min"]) * (area["y_max"] - area["y_min"]) if area else None,
            "resolution_m": state.grid.resolution if state.grid else None,
            "photo_resolution_m": state.photo_grid.resolution if state.photo_grid else None,
            "survey_altitude": mission.get("survey_altitude"),
            "planned_path_length_m": path_length(path) if path is not None else None,
            "waypoints": len(path) if path is not None else None,
            "auto_grid": state.auto_grid,
        },
        "ended": state.ended,
        "end_reason": state.end_reason or None,
        "flight": {
            "flight_time_s": state.mission_time,
            "path_length_m": state.flown_length(),
            "mean_speed_mps": float(np.mean(speeds)) if speeds else None,
            "max_speed_mps": float(np.max(speeds)) if speeds else None,
            "mean_agl_m": float(np.mean(heights)) if heights else None,
            "drones": sorted(state.drones),
        },
        "coverage": {
            "elevation_fraction": scanned,
            "photo_fraction": photographed,
            "elevation_pct": round(100 * scanned, 2),
            "photo_pct": round(100 * photographed, 2),
            "ray_hits": state.elevation.n_points if state.elevation else 0,
            "camera_frames_mapped": state.mosaic.n_frames if state.mosaic else 0,
            "surface_cells": int(state.surface.known.sum()) if state.surface else 0,
        },
    }


def _detection_summary(state: GCSState, records: list[dict], evaluation: dict | None) -> dict:
    tracker = state.tracker
    classes = [r["class"] for r in records if r["confirmed"]]
    if evaluation is not None:  # the single matches are in detections.json
        lists = ("matches", "unmatched_gt", "unmatched_pred")
        evaluation = {k: v for k, v in evaluation.items() if k not in lists}
    return {
        "detections": {
            "confirmed": len(classes),
            "tentative": len(records) - len(classes),
            "raw_detections": tracker.n_detections,
            "by_class": dict(Counter(classes)),
            "merge_radius_m": tracker.merge_radius,
            "merge_radius_by_class_m": tracker.class_radius,
            "min_hits": tracker.min_hits,
            "min_rate": tracker.min_rate,
        },
        "evaluation": evaluation,
    }


def _message_counts(state: GCSState) -> dict:
    counts = {
        "telemetry": state.counts[TELEMETRY],
        "scan": state.counts[SCAN],
        "camera": state.counts[CAMERA],
        **{f"errors_{k}": v for k, v in state.errors.items()},
    }
    if state.stale:
        counts["ignored_other_mission"] = dict(state.stale)
    return counts


def in_area(obj: dict, area: tuple[float, float, float, float] | None) -> bool:
    """Whether a true object lies inside the survey area. Without an area it does."""
    if area is None:
        return True
    x, y = obj["pos"][:2] if "pos" in obj else (obj["x"], obj["y"])
    return area[0] <= x <= area[1] and area[2] <= y <= area[3]


def scorecard(state: GCSState, evaluation: dict | None, terrain: dict | None) -> dict:
    """The headline numbers. People outside the survey area are counted apart, None is unknown."""
    scanned, photographed = state.coverage()
    closest = (state.end_fields.get("stats") or {}).get("closest_approach") or {}
    card = {
        "people_found": sum(ob.cls == "person" for ob in state.tracker.confirmed()),
        "people_total": None,
        "people_outside_area": None,
        "false_alarms": None,
        "pin_error_m": None,
        "people_pin_error_m": None,
        "map_height_error_m": None,
        "map_height_error_smooth_m": None,
        "coverage_pct": round(100 * scanned, 2),
        "photo_coverage_pct": round(100 * photographed, 2),
        "flight_time_s": round(state.mission_time, 2),
        "closest_approach_m": closest.get("closest_m"),
    }
    if evaluation is not None:
        matched = {m["gt"] for m in evaluation["matches"]}
        people = [j for j, g in enumerate(state.gt_objects) if g.get("class") == "person"]
        inside = [j for j in people if in_area(state.gt_objects[j], state.area)]
        outside = [j for j in people if j not in inside]
        card["people_found"] = len(matched.intersection(inside))
        card["people_total"] = len(inside)
        if outside:
            card["people_outside_area"] = {"found": len(matched.intersection(outside)), "total": len(outside)}
        card["false_alarms"] = evaluation["fp"]
        card["pin_error_m"] = evaluation["mean_err_xy_m"]
        card["people_pin_error_m"] = evaluation["per_class"].get("person", {}).get("mean_err_xy")
    if terrain is not None:
        card["map_height_error_m"] = (terrain["all"] or {}).get("rmse_m")
        card["map_height_error_smooth_m"] = (terrain["smooth"] or {}).get("rmse_m")
    return card


def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(float(seconds)), 60)
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def _metres(v: float | None, digits: int = 2) -> str:
    return "-" if v is None else f"{v:.{digits}f} m"


def report_markdown(
    summary: dict, confirmed: list[dict], gt_objects: list[dict] | None, warning: str | None = None
) -> str:
    """The text of ``report.md``: scorecard, maps and the list of finds."""
    flight = summary["flight"]
    lines = [
        f"# Mission report: {summary['mission']['name']}",
        "",
        f"{summary['created'].replace('T', ' ')} · end: {summary['end_reason'] or 'no END received'} · "
        f"flight {_duration(flight['flight_time_s'])}, {flight['path_length_m']:.0f} m flown",
        "",
        *([f"**Warning:** {warning}.", ""] if warning else []),
        "| Scorecard | |",
        "|---|---|",
        *_scorecard_rows(summary["scorecard"]),
        "",
        "![Photo map with the flight path and the pins](final_map_photo.png)",
        "",
        "![Elevation map with the flight path and the pins](final_map_elevation.png)",
        "",
        "## Finds",
        "",
        "| # | Class | x [m] | y [m] | z [m] | Confidence | Sightings | Ground truth | Pin error |",
        "|---|---|---|---|---|---|---|---|---|",
        *_find_rows(confirmed, has_truth=gt_objects is not None),
    ]
    if gt_objects:
        area = summary["mission"]["area"]
        found = {r.get("gt_id") for r in confirmed}
        lines += ["", _not_found(gt_objects, found, area_tuple(area) if area else None)]
    lines += [
        "",
        f"Pins are matched to the ground truth by class within {MATCH_RADIUS:g} m, nearest first; a confirmed pin "
        "without a match is a false alarm. People found counts the people inside the survey area, the area the drone "
        "was sent to search. The pin error is horizontal. The map height error compares the elevation map with the "
        "true terrain over the survey area; cells across a step are ambiguous, hence the second number. Coordinates "
        "are local ENU metres (x east, y north).",
        "",
    ]
    return "\n".join(lines)


def _scorecard_rows(card: dict) -> list[str]:
    found = f"**{card['people_found']}**"
    if card["people_total"] is not None:
        found = f"**{card['people_found']} / {card['people_total']}**"
    outside = card["people_outside_area"]
    if outside:
        found += f" in the survey area; outside it {outside['found']} / {outside['total']}"
    pin = _metres(card["pin_error_m"])
    if card["people_pin_error_m"] is not None:
        pin += f" (people {_metres(card['people_pin_error_m'])})"
    height = _metres(card["map_height_error_m"], 3)
    if card["map_height_error_m"] is not None:
        height += f" RMSE ({_metres(card['map_height_error_smooth_m'], 3)} away from steps)"
    rows = (
        ("People found", found),
        ("False alarms", "-" if card["false_alarms"] is None else card["false_alarms"]),
        ("Average pin error", pin),
        ("Map height error", height),
        ("Coverage", f"{card['coverage_pct']:.1f} % scanned, {card['photo_coverage_pct']:.1f} % photographed"),
        ("Flight time", _duration(card["flight_time_s"])),
        ("Closest approach to obstacles", _metres(card["closest_approach_m"], 1)),
    )
    return [f"| {name} | {value} |" for name, value in rows]


def _find_rows(confirmed: list[dict], has_truth: bool) -> list[str]:
    """One row per pin, people first."""
    if not confirmed:
        return ["| | no confirmed finds | | | | | | | |"]
    rows = []
    for r in sorted(confirmed, key=lambda r: (r["class"] != "person", r["class"], r["id"])):
        truth = r.get("gt_id")
        if truth is None:
            truth = "false alarm" if has_truth else "-"
        rows.append(
            f"| {r['id']} | {r['class']} | {r['x']:+.2f} | {r['y']:+.2f} | {r['z']:+.2f} | {r['confidence']:.2f} | "
            f"{r['hits']} | {truth} | {_metres(r.get('err_xy_m'))} |"
        )
    return rows


def _not_found(gt_objects: list[dict], found: set, area: tuple[float, float, float, float] | None) -> str:
    """The sentence about the objects without a pin; ``found`` holds the ids of the others."""
    inside = [g for g in gt_objects if in_area(g, area)]
    outside = [g for g in gt_objects if not in_area(g, area)]
    missed = [g for g in inside if g.get("id") not in found]
    people = [str(g.get("id")) for g in missed if g.get("class") == "person"]
    text = f"Not found: {len(missed)} of {len(inside)} ground-truth objects"
    if outside:
        text += " in the survey area"
    if people:
        text += f", people: {', '.join(people)}"
    text += "."
    if outside:
        lost = [str(g.get("id")) for g in outside if g.get("id") not in found]
        text += f" Outside it: {len(outside) - len(lost)} of {len(outside)} found"
        text += f" (not found: {', '.join(lost)})." if lost else "."
    return text


def format_summary(summary: dict) -> str:
    """A few lines for the terminal."""
    flight, coverage, detections = summary["flight"], summary["coverage"], summary["detections"]
    lines = [
        f"run {summary['run']}  mission '{summary['mission']['name']}'  end: {summary['end_reason']}",
        f"  flight {flight['flight_time_s']:.1f} s, {flight['path_length_m']:.1f} m flown",
        f"  coverage: scan {coverage['elevation_pct']:.1f} %, photo {coverage['photo_pct']:.1f} %  "
        f"({coverage['ray_hits']:,} hits)",
        f"  objects: {detections['confirmed']} confirmed ({detections['tentative']} tentative) "
        f"from {detections['raw_detections']} detections",
    ]
    evaluation = summary["evaluation"]
    if evaluation is not None:
        card = summary["scorecard"]
        precision, recall = ("-" if evaluation[k] is None else f"{evaluation[k]:.2f}" for k in ("precision", "recall"))
        lines += [
            f"  vs ground truth: precision {precision}, recall {recall}, "
            f"mean horizontal error {_metres(evaluation['mean_err_xy_m'], 3)}",
            f"  people found {card['people_found']} / {card['people_total']}, false alarms {card['false_alarms']}",
        ]
    if summary["terrain_error"] is not None and summary["terrain_error"]["all"] is not None:
        error = summary["terrain_error"]["all"]
        lines.append(f"  map height error: RMSE {error['rmse_m']:.3f} m over {error['cells']:,} cells")
    return "\n".join(lines)
