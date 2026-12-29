"""The results of a walk (``summary.json``) and the same as text (``summary.txt``)."""

from __future__ import annotations

import math
import sys
from argparse import Namespace
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from drone_lab.teaming.inputs import Pin
from drone_lab.teaming.outcome import (
    CONTACT_DISTANCE_M,
    approach_walk_metrics,
    closest_approach,
    contacts,
    falls_after,
    object_outlines,
    strict_success,
)
from drone_lab.teaming.robots import RobotProfile
from drone_lab.teaming.traversability import TraversabilityMap
from drone_lab.video import playback_speedup

from .plan import PERSON_RADIUS, RescuePlan, nearest_person, person_pose
from .walk_log import RobotWalk, WalkLog, WalkRow


def summarize_walk(
    args: Namespace, profile: RobotProfile, plan: RescuePlan, walk_log: WalkLog, interrupted: str | None
) -> dict:
    """The results of every robot, robot 0's at the top level, and the settings of the walk."""
    outlines = object_outlines(plan.site.objects)
    envs = [_robot_results(args, plan, walk_log, e, outlines, interrupted) for e in range(len(walk_log.robots))]
    arrived = [e for e in envs if e["arrived"]]
    strict = sum(e["strict_success"] for e in envs)
    several = len(envs) > 1
    summary = {
        **envs[0],
        "robot": profile.name,
        "planned_length_m": round(plan.route.length_m, 2),
        "approach": None if plan.route.approach is None else plan.route.approach.to_dict(),
        "approach_cfg": None if plan.approach_cfg is None else plan.approach_cfg.to_dict(),
        "robots": len(envs),
        "success_rate": round(len(arrived) / len(envs), 3),
        "strict_success_rate": round(strict / len(envs), 3),
        "strict_successes": strict,
        "arrivals": len(arrived),
        "success_radius_m": args.success_radius,
        "hold_s": args.hold,
        "sar_seed": None if args.plain_terrain else args.sar_seed,
        "falls_total": sum(e["falls"] for e in envs),
        "contact_distance_m": CONTACT_DISTANCE_M if outlines else None,
        "robots_touching_objects": sum(bool(e["objects_touched"]) for e in envs),
        "time_s_reached": [e["time_s"] for e in arrived] if several else None,
        "envs": envs if several else None,
        "person_xy": [round(float(v), 3) for v in plan.goal.xy],
        "goal_pin": plan.goal.to_dict(),
        "goal_check": plan.goal_check,
        "start_xy": [round(float(v), 3) for v in plan.site.start],
        "map": plan.site.label,
        "task": profile.task,
        "physics": profile.physics,
        "checkpoint": str(Path(profile.checkpoint).expanduser().resolve()),
        "level_checkpoint": str(Path(profile.level_checkpoint).resolve()) if profile.level_checkpoint else None,
        "cruise_speed_mps": profile.cruise_speed,
        "lookahead_m": profile.lookahead_m,
        "retries": args.retries,
        "sim_time_s": round(walk_log.time_s, 2),
        "interrupted": interrupted,
        "plan": plan.route.to_dict(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    if args.record_video:
        stride = max(1, args.video_stride)
        summary["video"] = {
            "file": "rescue.mp4",
            "fps": args.video_fps,
            "stride": stride,
            "speedup": playback_speedup(args.video_fps, walk_log.step_dt, stride),
            "camera": args.camera,
        }
    return summary


def _robot_results(
    args: Namespace, plan: RescuePlan, walk_log: WalkLog, env: int, outlines: list, interrupted: str | None
) -> dict:
    walk, rows, tmap = walk_log.robots[env], walk_log.rows_of(env), plan.tmap
    # on the plain terrain the simulator puts one person at the goal
    people = [plan.goal] if args.plain_terrain else plan.site.people
    xy = np.array([[r.x, r.y] for r in rows]).reshape(-1, 2)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cross_track = np.abs([r.cross_track_m for r in rows])
    speed = [math.hypot(r.vx_b, r.vy_b) for r in rows]
    closest, closest_m = closest_approach(xy, outlines)

    arrived = walk.reached_t is not None
    nearest = nearest_person(people, xy[-1]) if rows else None
    person_m = None if nearest is None else float(np.linalg.norm(nearest.xy - xy[-1]))
    fall_times = [f.t for f in walk.falls]
    held = walk.held_t is not None
    strict, strict_reason = strict_success(walk.reached_t, fall_times, held, person_m, args.success_radius)
    # The stop is measured against the person the robot was sent to, even where somebody else stands nearer to it. That
    # is the real person nearest to the goal, because a drone pin is a little off.
    target = nearest_person(people, plan.goal.xy)
    outline = None if target is None else person_outline(target, args)

    return {
        "env": env,
        "success": arrived,  # the same as "arrived", for the results from before that key
        "arrived": arrived,
        "strict_success": strict,
        "strict_failure": strict_reason or None,
        "hold_completed": held,
        "falls_after_arrival": falls_after(walk.reached_t, fall_times),
        "success_distance_m": _rounded(person_m, 3),
        "outcome": _outcome(walk, interrupted),
        "time_s": round(walk.reached_t if arrived else walk_log.time_s, 2),
        "walked_length_m": round(float(np.sum(steps[steps < 0.5])), 2),  # without the jumps of the respawns
        "falls": len(walk.falls),
        "fall_events": [
            {"t": round(f.t, 2), "x": round(f.x, 2), "y": round(f.y, 2), "cause": f.cause} for f in walk.falls
        ],
        "final_distance_to_person_m": _rounded(rows[-1].dist_person_m, 3) if rows else None,
        "final_distance_to_goal_m": _rounded(rows[-1].dist_goal_m, 3) if rows else None,
        "final_distance_to_true_person_m": None if args.plain_terrain else _rounded(person_m, 3),
        "progress_m": _rounded(walk.best_progress_m, 2),
        "cross_track_mean_m": _rounded(np.mean(cross_track), 3) if rows else None,
        "cross_track_max_m": _rounded(np.max(cross_track), 3) if rows else None,
        "mean_speed_mps": _rounded(np.mean(speed), 3) if rows else None,
        "min_clearance_m": _rounded(np.nanmin(tmap.sample(tmap.clearance, xy)), 3) if rows else None,
        "closest_object": closest,
        "closest_object_m": None if closest is None else round(closest_m, 3),
        "objects_touched": contacts(xy, outlines, CONTACT_DISTANCE_M),
        **stop_metrics(rows, tmap, walk, target, outline),
    }


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def _outcome(walk: RobotWalk, interrupted: str | None) -> str:
    if walk.reached_t is not None:
        return "reached"
    return walk.failure or ("interrupted" if interrupted else "timeout")


def person_outline(person: Pin, args: Namespace) -> np.ndarray | None:
    """The outline ``(K, 2)`` a stop is measured against: the real person's, on the plain terrain a circle."""
    if args.plain_terrain:
        a = np.radians(np.arange(0.0, 360.0, 5.0))
        radius = PERSON_RADIUS[person_pose(person, args.person_pose)]
        return person.xy + radius * np.column_stack([np.cos(a), np.sin(a)])
    return None if person.polygon is None else np.asarray(person.polygon, dtype=float)


def stop_metrics(
    rows: Sequence[WalkRow], tmap: TraversabilityMap, walk: RobotWalk, person: Pin | None, outline: np.ndarray | None
) -> dict:
    """How the robot stopped next to ``person`` (:func:`~drone_lab.teaming.outcome.approach_walk_metrics`)."""
    xy = np.array([(r.x, r.y) for r in rows], dtype=float).reshape(-1, 2)
    slope = np.full(len(xy), np.nan)
    known = np.isfinite(xy).all(axis=1)
    slope[known] = tmap.sample(tmap.slope_deg, xy[known])
    return approach_walk_metrics(
        [r.t for r in rows],
        xy,
        [r.yaw for r in rows],
        [math.hypot(r.vx_b, r.vy_b) for r in rows],
        [r.cmd_wz for r in rows],
        slope,
        walk.reached_t,
        walk.held_t,
        outline,
        np.full(2, np.nan) if person is None else person.xy,
    )


def format_summary(s: dict) -> str:
    """``summary.txt``: robot 0, then all robots when there are several."""
    radius, hold = s["success_radius_m"], s["hold_s"]
    strict = f"no ({s['strict_failure']}; radius {radius} m, hold {hold} s)"
    if s["strict_success"]:
        strict = f"yes (held {hold} s without a fall, within {radius} m of a real person)"
    falls = f" at {[(f['x'], f['y']) for f in s['fall_events']]}" if s["falls"] else ""
    level = f", on level ground {Path(s['level_checkpoint']).name}" if s.get("level_checkpoint") else ""
    lines = [
        f"Rescue finale ({s['robot']})",
        _line("outcome", s["outcome"] + (" (arrived)" if s["arrived"] else "")),
        _line("strict success", strict),
        _line("time", f"{s['time_s']:.1f} s" + ("" if s["arrived"] else " (not arrived)")),
        _line("path length", f"planned {s['planned_length_m']:.1f} m, walked {s['walked_length_m']:.1f} m"),
        _line("falls", f"{s['falls']}{falls}"),
        _line("stopped", _stopped_text(s)),
        approach_line(s),
        _line("next to person", _next_to_person_text(s)),
        _line("cross-track", f"mean {s['cross_track_mean_m']} m, max {s['cross_track_max_m']} m"),
        _line("mean speed", f"{s['mean_speed_mps']} m/s (cruise {s['cruise_speed_mps']} m/s)"),
        _line("min clearance", f"{s['min_clearance_m']} m to the nearest no-go cell (planning map)"),
        _line("physics / policy", f"{s['physics']} / {Path(s['checkpoint']).name} ({s['policy_kind']}){level}"),
        _line("sim / wall time", f"{s['sim_time_s']:.1f} s / {s['wall_time_s']:.0f} s"),
    ]
    if s["goal_check"]:
        check = s["goal_check"]
        text = f"{check['true_person']} ({check['pose']}), {check['pin_error_m']} m from their centre"
        lines.append(_line("drone's pin", text))
    if s["closest_object"] is not None:
        touched = f"; touched {', '.join(s['objects_touched'])}" if s["objects_touched"] else ""
        text = f"{s['closest_object']}, {s['closest_object_m']} m from the robot's centre{touched}"
        lines.append(_line("closest object", text))
    lines += _sensing_lines(s)
    if s["robots"] > 1:
        lines += _all_robots_lines(s)
    if s["interrupted"]:
        lines.append(_line("interrupted", s["interrupted"]))
    return "\n".join(lines)


def _line(name: str, text: str) -> str:
    return f"  {name:<17}: {text}"


def _stopped_text(s: dict) -> str:
    if s["final_distance_to_person_m"] is None:
        return "-"
    text = f"{s['final_distance_to_person_m']} m from the person"
    if s["goal_check"] and s["final_distance_to_true_person_m"] is not None:
        text += f" ({s['final_distance_to_true_person_m']} m from the real person's centre)"
    return text


def approach_line(s: dict) -> str:
    a = s["approach"]
    if a:
        flaws = f" ({', '.join(a['flaws'])})" if a["flaws"] else ""
        text = (
            f"a {a['leg_m']:.1f} m straight leg to a stop {a['stand_off_m']:.2f} m from the person's footprint, "
            f"facing them{flaws}"
        )
    elif s.get("approach_cfg"):
        text = (
            f"none, no stop {s['approach_cfg']['stand_off_m']:g} m or more from the person's footprint passes the "
            "rules: the planned route ends at the free cell nearest them"
        )
    else:
        text = "none, the route ends at the free cell nearest the person"
    return _line("approach", text)


def _next_to_person_text(s: dict) -> str:
    stand_off = _with_unit(s["stand_off_m"], 2, " m")
    heading = _with_unit(s["facing_error_deg"], 1, " deg")
    gap = _with_unit(s["body_gap_min_m"], 2, " m")
    return f"stand-off {stand_off} from their outline, heading {heading} off their centre, closest body gap {gap}"


def _with_unit(value: float | None, digits: int, unit: str) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def _sensing_lines(s: dict) -> list[str]:
    sensing, lines = s.get("sensing", {}), []
    if sensing.get("replan"):
        text = (
            f"{s['replans']} new route(s), {s['mapped_obstacle_cells']} cells found blocked, "
            f"{s['cleared_obstacle_cells']} of the drone's obstacle cells seen open"
        )
        lines.append(_line("own map", text))
    if sensing.get("localize"):
        loc = s["localization"]
        text = (
            f"{sensing['localize']}: error {loc.get('error_mean_m')} m on average, {loc.get('error_max_m')} m at most, "
            f"{loc.get('error_final_m')} m at the end; matches {loc['matches']}"
        )
        if "object_matches" in loc:
            text += f", object matches {loc['object_matches']}"
        lines.append(_line("pose estimate", text))
    return lines


def _all_robots_lines(s: dict) -> list[str]:
    n, envs, times, sensing = s["robots"], s["envs"], s["time_s_reached"], s.get("sensing", {})
    span = f", {min(times):.1f}-{max(times):.1f} s" if times else ""
    arrived = f"arrived {100 * s['success_rate']:.0f} % ({s['arrivals']}/{n}{span})"
    reasons = [e["strict_failure"] for e in envs if e["strict_failure"]]
    why = ", ".join(f"{reasons.count(r)} {r}" for r in sorted(set(reasons)))
    strict = f"{100 * s['strict_success_rate']:.0f} % ({s['strict_successes']}/{n})" + (f"; not: {why}" if why else "")
    lines = [
        _line("robots", f"{n}, {arrived}, {s['falls_total']} fall(s) in total"),
        _line("strict successes", strict),
    ]
    stops = _pooled_stops(envs)
    if stops:
        lines.append(_line("stops", stops))
    if s["contact_distance_m"] is not None:
        touching = f"{s['robots_touching_objects']} of {n} robots came within {s['contact_distance_m']} m of an object"
        lines.append(_line("touching objects", touching))
    if sensing.get("replan"):
        text = (
            f"{sensing['replans_total']} in total, {sensing['robots_replanned']} robot(s) planned again; "
            f"{sensing['mapped_obstacle_cells_mean']} cells found blocked per robot on average"
        )
        lines.append(_line("new routes", text))
    if "localization_error_mean_m" in sensing:
        text = (
            f"error {sensing['localization_error_mean_m']} m on average, "
            f"{sensing['localization_error_final_mean_m']} m at the end on average, "
            f"{sensing['localization_error_max_m']} m at most"
        )
        lines.append(_line("pose estimates", text))
    return lines


def _pooled_stops(envs: list[dict]) -> str:
    def values(key: str) -> list[float]:
        return [e[key] for e in envs if e[key] is not None]

    stand_off, facing, gaps = values("stand_off_m"), values("facing_error_deg"), values("body_gap_min_m")
    parts = []
    if stand_off:
        parts.append(f"stand-off {min(stand_off):.2f}-{max(stand_off):.2f} m ({len(stand_off)} robots)")
    if facing:
        parts.append(f"heading error at most {max(facing):.1f} deg")
    if gaps:
        parts.append(f"closest body gap {min(gaps):.2f} m")
    return ", ".join(parts)
