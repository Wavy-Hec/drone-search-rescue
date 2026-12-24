"""``--tour``: one route past the nearest people the robot can reach, in the cheapest order."""

from __future__ import annotations

import json
import shlex
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

from drone_lab.teaming.inputs import Pin
from drone_lab.teaming.planner import plan_path
from drone_lab.teaming.plots import plot_tour
from drone_lab.teaming.robots import RobotProfile
from drone_lab.teaming.tour import TourResult, plan_tour
from drone_lab.teaming.traversability import TraversabilityMap, compute_traversability

from .log import log
from .plan import goal_footprints, log_traversability, planning_record
from .site import load_site


def run_tour(args: Namespace, profile: RobotProfile, run_dir: Path, leg_command: list[str]) -> int:
    """Plan the tour and write ``tour.png``, ``tour.json`` and ``tour_legs.sh``; returns the exit code (2: no route).

    ``leg_command`` is the start of the command that walks one leg: the script and the options of this run.
    """
    site = load_site(args)
    people = [p for p in site.pins if p.label == "person"]
    people.sort(key=lambda p: float(np.linalg.norm(p.xy - site.start)))
    if not people:
        log("no person pin: nobody to visit")
        return 2

    t0 = time.time()
    footprints = goal_footprints(site.pins, people, args.person_pose)
    tmap = compute_traversability(
        site.elevation, site.grid, profile.traversability, footprints=footprints, obstacles=site.obstacles
    )
    log_traversability(tmap, profile, site, args.obstacle_height)
    reachable = _reachable_people(tmap, site.start, people, args.max_goal_snap)
    if not reachable:
        return 2
    chosen = reachable[: args.tour] if args.tour else reachable
    tour = plan_tour(tmap, site.start, [p.xy for p in chosen], max_goal_snap_m=args.max_goal_snap)
    if not tour.success:
        log(f"no tour: {tour.message}")
        return 2
    visited = [chosen[i] for i in tour.order]
    stranded = [chosen[i] for i in tour.stranded]
    unreachable = [p for p in people if p not in reachable]
    for person in stranded:
        log(
            f"left out {person.label} {person.id} at {person.xy.round(2).tolist()}: no visiting order takes them in "
            "with the others (the robot could not walk back out of where one of them has it stop)"
        )
    left_out = f", {len(stranded)} left out" if stranded else ""
    log(
        f"tour ({time.time() - t0:.2f} s): {len(visited)} of {len(people)} people ({len(unreachable)} not reachable"
        f"{left_out}), order {tour.method}: {tour.length_m:.1f} m, cost {tour.cost:.1f}, about "
        f"{tour.length_m / profile.cruise_speed:.0f} s of walking at {profile.cruise_speed:g} m/s"
    )
    _print_legs(tour, visited, profile.cruise_speed)

    source = site.label
    if unreachable:
        source += f"  |  {len(unreachable)} of the {len(people)} people not reachable"
    if stranded:
        source += f"  |  {len(stranded)} left out (no way back up)"
    plot_tour(tmap, tour, run_dir / "tour.png", pins=site.pins, source=source, theme=args.theme, robot=profile.name)
    record = {
        **planning_record(profile, site, tmap),
        "sar_seed": None if args.plain_terrain else args.sar_seed,
        "people": len(people),
        "max_people": args.tour or None,
        "order": [p.id for p in visited],
        "unreachable": [p.id for p in unreachable],
        "stranded": [p.id for p in stranded],
        "method": tour.method,
        "length_m": round(tour.length_m, 3),
        "cost": round(tour.cost, 3),
        "cruise_speed_mps": profile.cruise_speed,
        "walk_time_s": round(tour.length_m / profile.cruise_speed, 1),
        "legs": _leg_records(tour, visited, profile.cruise_speed),
        "pins": [p.to_dict() for p in site.pins],
        "traversability_cfg": profile.traversability.to_dict(),
        "traversability": tmap.summary(),
    }
    (run_dir / "tour.json").write_text(json.dumps(record, indent=1))
    _write_leg_script(run_dir, tour, visited, leg_command)
    log(f"wrote {run_dir / 'tour.png'}, tour.json and tour_legs.sh")
    return 0


def _reachable_people(tmap: TraversabilityMap, start: np.ndarray, people: list[Pin], max_snap: float) -> list[Pin]:
    reachable = []
    for person in people:
        alone = plan_path(tmap, start, person.xy, max_goal_snap_m=max_snap, smooth=False)
        if alone.start_failed:
            log(f"no route from the start {start.round(2).tolist()}: {alone.message}")
            return []
        if alone.success:
            reachable.append(person)
        else:
            log(f"no route to {person.label} {person.id} at {person.xy.round(2).tolist()}: {alone.message}")
    if not reachable:
        log("no route: none of the people can be reached")
    return reachable


def _print_legs(tour: TourResult, people: list[Pin], speed: float) -> None:
    print(" leg  person        from x, y [m]      stop x, y [m]     length [m]     cost   time [s]", flush=True)
    for number, (leg, person) in enumerate(zip(tour.legs, people, strict=True), start=1):
        (x0, y0), (x1, y1) = leg.start_snapped_xy, leg.goal_snapped_xy
        print(
            f" {number:3d}  {person.id:<12} {x0:8.2f}, {y0:7.2f}   {x1:8.2f}, {y1:7.2f}   {leg.length_m:10.1f} "
            f"{leg.graph_cost:8.1f} {leg.length_m / speed:10.0f}",
            flush=True,
        )


def _leg_records(tour: TourResult, people: list[Pin], speed: float) -> list[dict]:
    return [
        {
            "leg": number,
            "pin": person.to_dict(),
            "from_xy": [round(float(v), 4) for v in leg.start_snapped_xy],
            "stop_xy": [round(float(v), 4) for v in leg.goal_snapped_xy],
            "stop_to_person_m": round(leg.goal_snap_m, 3),
            "length_m": round(leg.length_m, 3),
            "cost": round(leg.graph_cost, 3),
            "walk_time_s": round(leg.length_m / speed, 1),
            "path_xy": np.round(leg.path_xy, 4).tolist(),
            "path_z": np.round(leg.path_z, 4).tolist(),
        }
        for number, (leg, person) in enumerate(zip(tour.legs, people, strict=True), start=1)
    ]


def _write_leg_script(run_dir: Path, tour: TourResult, people: list[Pin], leg_command: list[str]) -> None:
    """``tour_legs.sh``: one command per leg; options given to it reach every leg."""
    script, *options = leg_command
    lines = [
        "#!/usr/bin/env bash",
        f"# The legs of the tour in {run_dir}, to walk one after another in the simulator.",
        "# Each command plans its own leg again, from the tour's stop to the next person, with the tour's footprints",
        "# (--tour_footprints) and its stops (--standoff 0), so it finds the leg of tour.png. Options given to this",
        "# script go to every leg, e.g.: bash tour_legs.sh --video",
    ]
    for number, (leg, person) in enumerate(zip(tour.legs, people, strict=True), start=1):
        x, y = leg.start_xy
        words = ["python", script, "--start", f"{x:.3f}", f"{y:.3f}", "--goal_pin", person.id, "--tour_footprints"]
        words += ["--standoff", "0", "--out", f"{run_dir}_leg{number}", *options]
        lines.append(shlex.join(words) + ' "$@"')
    (run_dir / "tour_legs.sh").write_text("\n".join(lines) + "\n")
