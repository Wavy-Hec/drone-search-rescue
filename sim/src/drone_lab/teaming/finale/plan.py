"""Choose the person, plan the route to them and write it down (``plan.png``, ``plan.json``)."""

from __future__ import annotations

import json
import sys
import time
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from drone_lab.teaming.approach import ApproachCfg, plan_approach
from drone_lab.teaming.inputs import Pin, footprints_from_pins, select_goal_pin
from drone_lab.teaming.planner import PlanResult, plan_path
from drone_lab.teaming.plots import plot_plan
from drone_lab.teaming.robots import RobotProfile
from drone_lab.teaming.traversability import Footprint, TraversabilityMap, compute_traversability

from .log import log
from .site import Site, load_site

DEFAULT_GOAL = (-4.5, -12.5)
GOAL_BAND_M = (15.0, 25.0)  # how far from the start the default person is: a walk of a good length for a demo

# Footprint radius of a person known only by a pin [m]: the body with outstretched arms (1.8 m lying, 1.7 m from hand to
# hand standing) and about 0.3 m for the error of the pin.
PERSON_RADIUS = {"lying": 1.2, "standing": 0.7}


@dataclass
class RescuePlan:
    """The route to one person and what it was planned from."""

    site: Site
    tmap: TraversabilityMap
    route: PlanResult
    goal: Pin
    pins: list[Pin]  # the site's pins, with the goal among them
    person: Footprint | None  # what the final approach is planned to, None without one
    approach_cfg: ApproachCfg | None
    goal_check: dict | None  # which real person the drone's pin marks, and how far off it is

    @property
    def final_leg_m(self) -> float:
        """Length of the straight leg the route ends in, 0 without an approach."""
        return 0.0 if self.route.approach is None else float(self.route.approach.leg_m)


def person_pose(pin: Pin, default: str) -> str:
    """``lying`` or ``standing``, a key of :data:`PERSON_RADIUS`."""
    return "lying" if (pin.pose or default).startswith("lying") else "standing"


def approach_settings(stand_off_m: float, lookahead_m: float) -> ApproachCfg | None:
    """The final approach that stops ``stand_off_m`` from the person, None for 0.

    The legs are at least a look-ahead long: only then does the path follower stop at the line across their end.
    """
    if stand_off_m <= 0.0:
        return None
    cfg = ApproachCfg(stand_off_m=float(stand_off_m))
    leg = round(cfg.goal_slowdown_m + lookahead_m, 9)
    return replace(cfg, lookahead_m=lookahead_m, leg_m=leg, leg_min_m=lookahead_m, leg_max_m=max(cfg.leg_max_m, leg))


def goal_footprints(pins: list[Pin], goals: Sequence[Pin], default_pose: str) -> list[Footprint]:
    """Footprints of all pins; a goal without an exact outline gets a circle of :data:`PERSON_RADIUS`, listed last."""
    footprints = footprints_from_pins(pins)
    for goal in goals:
        if goal.polygon is None:
            footprints = [f for f in footprints if not _is_at(f, goal)]
            radius = PERSON_RADIUS[person_pose(goal, default_pose)]
            footprints.append(Footprint(goal.x, goal.y, radius, "person (goal)"))
    return footprints


def _is_at(footprint: Footprint, pin: Pin) -> bool:
    return abs(footprint.x - pin.x) < 1e-6 and abs(footprint.y - pin.y) < 1e-6


def plan_rescue(args: Namespace, profile: RobotProfile, run_dir: Path) -> RescuePlan:
    """Plan the route the command line asks for and write its files, also when there is no route."""
    site = load_site(args)
    candidates, pins = _goal_candidates(args, site)
    t0 = time.time()
    plan = _plan_to_first_reachable(args, profile, site, candidates, pins)
    _log_plan(args, profile, plan, time.time() - t0)

    plot_plan(
        plan.tmap,
        plan.route,
        run_dir / "plan.png",
        pins=pins,
        goal_pin=plan.goal,
        source=site.label,
        theme=args.theme,
        robot=profile.name,
    )
    _write_plan(args, profile, plan, run_dir / "plan.json")
    _save_traversability(run_dir / "traversability.npz", plan.tmap)
    log(f"wrote {run_dir / 'plan.png'} and plan.json")
    return plan


def _goal_candidates(args: Namespace, site: Site) -> tuple[list[Pin], list[Pin]]:
    """The people to try, best first, and the pins with a person placed by ``--goal`` among them."""
    if args.goal is not None:
        goal = Pin(id="goal", label="person", x=args.goal[0], y=args.goal[1], pose=args.person_pose)
        others = [p for p in site.pins if not (p.label == "person" and np.linalg.norm(p.xy - goal.xy) < 0.5)]
        return [goal], [*others, goal]
    if args.goal_pin is not None:
        chosen = select_goal_pin(site.pins, pin_id=args.goal_pin)
        if chosen is None:
            sys.exit(f"[rescue] no pin with id {args.goal_pin}")
        return [chosen], site.pins
    people = [p for p in site.pins if p.label == "person"]
    if not people:
        log("no person pin; using the default goal")
        goal = Pin(id="goal", label="person", x=DEFAULT_GOAL[0], y=DEFAULT_GOAL[1], pose=args.person_pose)
        return [goal], [*site.pins, goal]

    near, far = GOAL_BAND_M

    def rank(p: Pin) -> tuple[bool, bool, float]:
        d = float(np.linalg.norm(p.xy - site.start))
        return not near <= d <= far, not p.pose.startswith("lying"), abs(d - 0.5 * (near + far))

    return sorted(people, key=rank), site.pins


def _plan_to_first_reachable(
    args: Namespace, profile: RobotProfile, site: Site, candidates: list[Pin], pins: list[Pin]
) -> RescuePlan:
    """The route to the first of ``candidates`` that has one, else the failed plan to the last one tried."""
    approach_cfg = approach_settings(args.standoff, profile.lookahead_m)
    people = [p for p in pins if p.label == "person"]
    for goal in candidates:
        footprints = goal_footprints(pins, people if args.tour_footprints else [goal], args.person_pose)
        tmap = compute_traversability(
            site.elevation, site.grid, profile.traversability, footprints=footprints, obstacles=site.obstacles
        )
        person = None
        if approach_cfg is not None and goal.label == "person":
            person = next(f for f in reversed(footprints) if _is_at(f, goal))
            route = plan_approach(
                tmap,
                site.start,
                person,
                face_xy=goal.face_xy,
                cfg=approach_cfg,
                max_goal_snap_m=args.max_goal_snap,
            )
        else:
            route = plan_path(tmap, site.start, goal.xy, max_goal_snap_m=args.max_goal_snap)
        if route.success:
            break
        if route.start_failed:  # nobody else can be reached from there either
            log(f"no route from the start {site.start.round(2).tolist()}: {route.message}")
            break
        log(f"no route to {goal.label} {goal.id} at {goal.xy.round(2).tolist()}: {route.message}")
    return RescuePlan(
        site=site,
        tmap=tmap,
        route=route,
        goal=goal,
        pins=pins,
        person=person,
        approach_cfg=None if person is None else approach_cfg,
        goal_check=_check_against_truth(site, goal),
    )


def _check_against_truth(site: Site, goal: Pin) -> dict | None:
    if not site.drone_pins or not site.people or goal.id == "goal":
        return None
    person = nearest_person(site.people, goal.xy)
    error = float(np.linalg.norm(person.xy - goal.xy))
    return {"true_person": person.id, "pose": person.pose, "pin_error_m": round(error, 3)}


def nearest_person(people: Sequence[Pin], xy: np.ndarray) -> Pin | None:
    return min(people, key=lambda p: float(np.linalg.norm(p.xy - xy)), default=None)


def _log_plan(args: Namespace, profile: RobotProfile, plan: RescuePlan, seconds: float) -> None:
    goal, start, check = plan.goal, plan.site.start, plan.goal_check
    log_traversability(plan.tmap, profile, plan.site, args.obstacle_height)
    log(
        f"goal: {goal.label} {goal.id} at {goal.xy.round(2).tolist()}{f' ({goal.pose})' if goal.pose else ''}, "
        f"{np.linalg.norm(goal.xy - start):.1f} m from the start {start.round(2).tolist()}"
    )
    log(f"plan ({seconds:.2f} s): {plan.route.message}")
    if plan.route.success and plan.approach_cfg is not None:
        _log_approach(plan, args.max_goal_snap)
    if check is not None:
        log(
            f"check: the pin marks {check['true_person']} ({check['pose']}), {check['pin_error_m']:.2f} m from that "
            "person's true centre"
        )


def _log_approach(plan: RescuePlan, max_goal_snap: float) -> None:
    a, cfg = plan.route.approach, plan.approach_cfg
    if a is None:
        log(
            f"approach: no stop {cfg.stand_off_m:g} m or more from the person's footprint and within "
            f"{max_goal_snap - cfg.goal_snap_margin_m:g} m of their centre passes the rules (the ground at the stop "
            "and along the leg, a free leg the robot can reach, the turn onto it): the route ends at the free cell "
            "nearest them, as with --standoff 0"
        )
    else:
        log(
            f"approach: stops {a.stand_off_m:.2f} m from the person's footprint at {a.bearing_deg:.0f} deg from their "
            f"centre (side cost {a.side_cost:.2f}), facing them at the end of a {a.leg_m:.1f} m straight leg; flaws: "
            + (", ".join(a.flaws) or "none")
        )


def log_traversability(tmap: TraversabilityMap, profile: RobotProfile, site: Site, obstacle_height: float) -> None:
    log(f"traversability ({profile.name} limits) {tmap.summary()}")
    if site.obstacles is not None:
        marked, added = _surface_obstacle_counts(tmap)
        log(
            f"surface map: {marked} cells with something standing more than {obstacle_height:g} m above the terrain "
            f"map are no-go areas; {added} of them were open ground for the terrain limits and the pins"
        )


def _surface_obstacle_counts(tmap: TraversabilityMap) -> tuple[int, int]:
    """Cells the surface map closes, and how many of them neither the terrain nor a pin closes already."""
    marked = tmap.lethal_obstacles
    return int(marked.sum()), int((marked & ~tmap.lethal_terrain & ~tmap.lethal_objects).sum())


def planning_record(profile: RobotProfile, site: Site, tmap: TraversabilityMap) -> dict:
    """The keys ``plan.json`` and ``tour.json`` begin with."""
    marked, added = _surface_obstacle_counts(tmap)
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "robot": profile.key,
        "map_mode": site.mode,
        "map_source": site.source,
        "pins_source": site.pins_source,
        "grid": site.grid.to_dict(),
        "apron_cells": site.apron_cells,
        "surface_obstacle_cells": marked,
        "surface_obstacle_cells_added": added,
        "start_requested_xy": site.requested_start.tolist(),
        "start_xy": site.start.tolist(),
    }


def _write_plan(args: Namespace, profile: RobotProfile, plan: RescuePlan, path: Path) -> None:
    goal, route = plan.goal, plan.route
    record = {
        **planning_record(profile, plan.site, plan.tmap),
        "person_xy": goal.xy.tolist(),
        "person_pose": goal.pose or args.person_pose,
        "sar_seed": None if args.plain_terrain else args.sar_seed,
        "goal_pin": goal.to_dict(),
        "goal_check": plan.goal_check,
        "pins": [p.to_dict() for p in plan.pins],
        "traversability_cfg": profile.traversability.to_dict(),
        "traversability": plan.tmap.summary(),
        "approach_cfg": None if plan.approach_cfg is None else plan.approach_cfg.to_dict(),
        "plan": route.to_dict(),
        "path_xy": np.round(route.path_xy, 4).tolist(),
        "path_z": np.round(route.path_z, 4).tolist(),
        "raw_xy": np.round(route.raw_xy, 4).tolist(),
    }
    path.write_text(json.dumps(record, indent=1))


def _save_traversability(path: Path, tmap: TraversabilityMap) -> None:
    g = tmap.grid
    layers = ("elevation", "cost", "lethal", "slope_deg", "step", "roughness", "clearance")
    np.savez_compressed(
        path,
        **{name: getattr(tmap, name) for name in layers},
        grid=np.array([g.x_min, g.y_min, g.resolution, g.nx, g.ny]),
    )
