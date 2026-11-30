"""The final approach: the stop next to the person, its side, the straight leg and the rules that refuse a stop.

Synthetic maps with the custom quadruped's limits (slope 23 deg, cross-slope weight 6, robot radius 0.45 m); a person
lying is a 1.8 m x 0.6 m outline, one sitting 0.7 m x 0.6 m.

numpy + scipy only (runs in env_isaaclab with ``python tests/test_teaming_approach.py`` or under pytest).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
from _runner import main_for

RES = 0.25


def _cfg(**kw):
    from drone_lab.teaming import TraversabilityCfg

    base = dict(
        max_slope_deg=23.0,
        max_step_m=0.15,
        max_roughness_m=0.05,
        footprint_radius_m=0.45,
        robot_radius_m=0.45,
        w_cross_slope=6.0,
    )
    base.update(kw)
    return TraversabilityCfg(**base)


def _grid(width_m: float, height_m: float):
    from drone_lab.mapping import GridSpec

    return GridSpec(0.0, 0.0, RES, int(round(width_m / RES)), int(round(height_m / RES)))


def _centres(grid):
    x = grid.x_min + (np.arange(grid.nx) + 0.5) * RES
    y = grid.y_min + (np.arange(grid.ny) + 0.5) * RES
    return np.meshgrid(x, y)


def _person(x: float, y: float, length: float = 1.8, width: float = 0.6, yaw: float = 0.0):
    """A person's outline: a box ``length`` along ``yaw`` and ``width`` across, centred at (x, y)."""
    from drone_lab.teaming import Footprint

    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(a * length / 2, b * width / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    poly = tuple((x + c * u - s * v, y + s * u + c * v) for u, v in corners)
    return Footprint(x, y, math.hypot(length, width) / 2, "person", polygon=poly)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _to_go(plan) -> np.ndarray:
    """Distance from each point of the route to its end, along it [m]."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(plan.path_xy, axis=0), axis=1))])
    return s[-1] - s


def _leg_points(plan):
    """The points of the route on the approach's leg (its start included)."""
    return plan.path_xy[_to_go(plan) <= plan.approach.leg_m + 1e-9]


def _head(plan):
    """The route up to the start of the approach's leg."""
    return plan.path_xy[_to_go(plan) >= plan.approach.leg_m - 1e-9]


def _same_plan(a, b) -> bool:
    arrays = ("cells", "raw_xy", "shortcut_xy", "path_xy", "path_z")
    same_arrays = all(np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True) for k in arrays)
    return same_arrays and a.to_dict() == b.to_dict() and a.message == b.message


def test_flat_ground_stops_beside_the_person_facing_them():
    from drone_lab.teaming import compute_traversability, plan_approach, plan_path
    from drone_lab.teaming.approach import ApproachCfg, footprint_distance
    from drone_lab.teaming.planner import path_cost

    g = _grid(24.0, 16.0)
    person = _person(12.0, 8.0)  # lying along x, on the back (no face direction)
    t = compute_traversability(np.zeros(g.shape), g, _cfg(), footprints=[person])
    plan = plan_approach(t, (2.0, 2.0), person)
    a = plan.approach
    assert plan.success and a is not None and "approach" in plan.message, plan.message
    stop = plan.path_xy[-1]
    # the route ends exactly at the stop, 1 m from the outline; the result holds the stop as its goal
    assert np.array_equal(stop, a.stop_xy) and np.array_equal(plan.goal_snapped_xy, stop)
    assert abs(footprint_distance(person, stop[None])[0] - 1.0) < 1e-6 and abs(a.stand_off_m - 1.0) < 1e-6
    assert abs(plan.goal_snap_m - np.linalg.norm(stop - [12.0, 8.0])) < 1e-12
    # facing the person's centre, at the end of a straight leg of leg_m along that heading
    to_centre = math.atan2(8.0 - stop[1], 12.0 - stop[0])
    assert abs(_wrap(a.yaw - to_centre)) < 1e-9 and abs(_wrap(math.radians(a.bearing_deg) - to_centre - math.pi)) < 1e-9
    leg = _leg_points(plan)
    across = (leg - stop) @ np.array([-math.sin(a.yaw), math.cos(a.yaw)])
    assert a.leg_m == ApproachCfg().leg_m and not a.flaws and len(leg) >= 20 and np.abs(across).max() < 1e-9
    assert np.allclose(a.leg_start_xy, stop - a.leg_m * np.array([math.cos(a.yaw), math.sin(a.yaw)]))
    # beside the body rather than at the head or the feet, on a route as evenly spaced and free as any
    assert a.side_cost < 0.3
    seg = np.linalg.norm(np.diff(plan.path_xy, axis=0), axis=1)
    assert seg.max() <= 0.1 + 1e-9 and math.isfinite(plan.path_cost)
    assert abs(plan.path_cost - path_cost(t, plan.path_xy)) < 1e-9
    assert np.array_equal(plan.raw_xy[-2:], np.vstack([a.leg_start_xy, a.stop_xy]))
    # plain JSON in the plan's summary; plan_path has no approach
    d = json.loads(json.dumps(plan.to_dict()))["approach"]
    assert d["leg_m"] == 2.0 and d["flaws"] == [] and len(d["stop_xy"]) == 2 and isinstance(d["yaw"], float)
    assert plan_path(t, (2.0, 2.0), (12.0, 8.0)).to_dict()["approach"] is None


def test_stops_on_the_side_the_person_faces():
    """A person sitting and facing +x, the robot coming from their front right: the side weight moves the stop in
    front of the face, and a wall there moves it to the person's side."""
    from drone_lab.teaming import compute_traversability, plan_approach
    from drone_lab.teaming.approach import ApproachCfg

    g = _grid(24.0, 16.0)
    person = _person(12.0, 8.0, length=0.7, width=0.6)
    face = (1.0, 0.0)
    t = compute_traversability(np.zeros(g.shape), g, _cfg(), footprints=[person])
    front = plan_approach(t, (16.0, 1.0), person, face_xy=face)
    near = plan_approach(t, (16.0, 1.0), person, face_xy=face, cfg=ApproachCfg(w_side=0.0))
    assert front.approach is not None and near.approach is not None
    assert front.approach.side_cost < 0.15 < near.approach.side_cost
    assert abs(_wrap(math.radians(front.approach.bearing_deg))) < math.radians(45.0)
    xx, yy = _centres(g)
    z = np.where((xx > 13.6) & (xx < 14.4) & (np.abs(yy - 8.0) < 3.0), 1.0, 0.0)  # a wall 1 m high
    walled = compute_traversability(z, g, _cfg(), footprints=[person])
    side = plan_approach(walled, (16.0, 1.0), person, face_xy=face)
    assert side.approach is not None and side.approach.side_cost >= 0.4


def test_the_turn_onto_the_leg_is_limited():
    """Coming from behind a person who faces away, the stop in front of their face would need a turn of about 180
    deg onto its leg: it is left out, and so is every stop the route would have to turn back to."""
    from drone_lab.teaming import compute_traversability, plan_approach
    from drone_lab.teaming.approach import ApproachCfg, _turn_onto

    g = _grid(24.0, 16.0)
    person = _person(12.0, 8.0, length=0.7, width=0.6)
    t = compute_traversability(np.zeros(g.shape), g, _cfg(), footprints=[person])
    plan = plan_approach(t, (2.0, 8.0), person, face_xy=(1.0, 0.0))
    a, cfg = plan.approach, ApproachCfg()
    assert a is not None and abs(_wrap(math.radians(a.bearing_deg) - math.pi)) < math.radians(90.0)
    head = _head(plan)
    assert np.allclose(head[-1], a.leg_start_xy)
    assert _turn_onto(head, np.array([math.cos(a.yaw), math.sin(a.yaw)]), cfg.lookahead_m) <= cfg.max_junction_deg
    # with the side weighing more than the walk round the person, it is the turn that leaves the front out
    heavy = ApproachCfg(w_side=20.0)
    kept = plan_approach(t, (2.0, 8.0), person, face_xy=(1.0, 0.0), cfg=heavy)
    turned = plan_approach(t, (2.0, 8.0), person, face_xy=(1.0, 0.0), cfg=replace(heavy, max_junction_deg=180.0))
    assert kept.approach.side_cost > 0.3 and turned.approach.side_cost < 0.05


def test_a_stop_falling_towards_the_person_is_refused():
    """A person at the bottom of a 15 deg conical pit: every stop falls towards them by 15 deg, more than
    max_descent_deg, so the plan is plan_path's, bit for bit; with a 20 deg limit a stop is found."""
    from drone_lab.teaming import compute_traversability, plan_approach, plan_path
    from drone_lab.teaming.approach import ApproachCfg

    g = _grid(24.0, 16.0)
    xx, yy = _centres(g)
    r = np.hypot(xx - 12.0, yy - 8.0)
    z = math.tan(math.radians(15.0)) * np.clip(r, 0.0, 5.0)
    person = _person(12.0, 8.0)
    t = compute_traversability(z, g, _cfg(), footprints=[person])
    today = plan_path(t, (2.0, 8.0), (12.0, 8.0), max_goal_snap_m=2.5)
    plan = plan_approach(t, (2.0, 8.0), person)
    assert today.success and plan.approach is None and _same_plan(plan, today)
    steep_ok = plan_approach(t, (2.0, 8.0), person, cfg=ApproachCfg(max_descent_deg=20.0))
    assert steep_ok.approach is not None and steep_ok.approach.stand_off_m >= 1.0
    # a start the planner cannot use: plan_path's failure as it is
    bad = plan_approach(t, (-5.0, 8.0), person)
    assert not bad.success and bad.failure == "start_outside" and bad.approach is None


def test_a_steep_start_makes_the_leg_longer():
    """The person on the flat floor of a pit whose wall is a 1 m wide band of 21 deg: the leg_m leg would start on
    the band, too steep to turn on, so the leg grows until its start is on gentle ground."""
    from drone_lab.teaming import compute_traversability, plan_approach
    from drone_lab.teaming.approach import ApproachCfg, _max_slope_near

    g = _grid(24.0, 20.0)
    xx, yy = _centres(g)
    r = np.hypot(xx - 12.0, yy - 10.0)
    z = math.tan(math.radians(21.0)) * np.clip(r - 2.4, 0.0, 1.0)
    person = _person(12.0, 10.0)
    t = compute_traversability(z, g, _cfg(), footprints=[person])
    plan = plan_approach(t, (2.0, 2.0), person)
    a, cfg = plan.approach, ApproachCfg()
    assert a is not None and not a.flaws and cfg.leg_m < a.leg_m <= cfg.leg_max_m, plan.message
    assert _max_slope_near(t, a.leg_start_xy, cfg.lookahead_m) < cfg.turn_slope_deg
    assert t.sample(t.slope_deg, a.stop_xy[None])[0] < 1.0  # the stop is on the floor
    assert np.abs((_leg_points(plan) - a.stop_xy) @ np.array([-math.sin(a.yaw), math.cos(a.yaw)])).max() < 1e-9


def test_a_leg_never_climbs_more_steeply_than_the_limit():
    """The person faces west, towards a 12 deg ramp they lie just above; the best stop is on that side. Without a
    climb limit the robot comes straight up the ramp and its leg ends there; with an 8 deg limit that leg would
    climb too steeply, so the robot gets up the gentle lane to the north and stops on another side."""
    from drone_lab.teaming import compute_traversability, plan_approach
    from drone_lab.teaming.planner import cost_to_come, snap_to_free

    g = _grid(24.0, 16.0)
    xx, yy = _centres(g)
    top = 2.0 * math.tan(math.radians(12.0))
    ramp = math.tan(math.radians(12.0)) * np.clip(xx - 10.0, 0.0, 2.0)
    lane = np.minimum(math.tan(math.radians(4.0)) * np.clip(xx - 10.0, 0.0, None), top)
    z = np.where(yy < 10.0, ramp, lane)
    person = _person(13.6, 5.0, length=0.7, width=0.6)
    face = (-1.0, 0.0)
    free = plan_approach(compute_traversability(z, g, _cfg(), footprints=[person]), (2.0, 5.0), person, face_xy=face)
    assert free.approach is not None and abs(_wrap(math.radians(free.approach.bearing_deg) - math.pi)) < 0.2
    assert free.approach.leg_start_xy[0] < 12.0  # on the ramp: the leg climbs it
    t = compute_traversability(z, g, _cfg(max_climb_deg=8.0), footprints=[person])
    plan = plan_approach(t, (2.0, 5.0), person, face_xy=face)
    a = plan.approach
    assert a is not None and abs(_wrap(math.radians(a.bearing_deg) - math.pi)) > math.radians(45.0), plan.message
    p = plan.path_xy
    d = np.diff(p, axis=0)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    assert not t.no_climb_at(p[:-1], u).any() and not t.no_climb_at(p[1:], u).any()
    iy, ix, _ = t.world_to_cell(np.array([2.0]), np.array([5.0]))
    come = cost_to_come(t, snap_to_free(np.isfinite(t.cost), (int(iy[0]), int(ix[0])))[0])
    jy, jx, _ = t.world_to_cell(a.leg_start_xy[:1], a.leg_start_xy[1:])
    assert math.isfinite(come[jy[0], jx[0]])


def test_a_drone_pin_gets_a_stop_around_its_circle():
    from drone_lab.teaming import Footprint, compute_traversability, plan_approach
    from drone_lab.teaming.approach import stand_off_point

    g = _grid(24.0, 16.0)
    pin = Footprint(12.0, 8.0, 1.2, "person (goal)")  # a lying person's drone pin: no outline, no face
    t = compute_traversability(np.zeros(g.shape), g, _cfg(), footprints=[pin])
    plan = plan_approach(t, (2.0, 2.0), pin)
    a = plan.approach
    assert a is not None and a.side_cost == 0.0
    assert abs(np.linalg.norm(a.stop_xy - [12.0, 8.0]) - 2.2) < 1e-9 and abs(a.stand_off_m - 1.0) < 1e-9
    assert np.allclose(stand_off_point(pin, math.pi / 2, 1.0), [12.0, 10.2])
    # beyond the goal snap no stop is close enough: plan_path's result
    assert plan_approach(t, (2.0, 2.0), pin, max_goal_snap_m=2.1).approach is None


def test_a_stop_keeps_a_margin_inside_the_goal_snap():
    """The success radius is measured from the real person and the stop is planned from the pin, so no stop lies
    within goal_snap_margin_m of max_goal_snap_m: a ring whose stops are 2.45 m from a pin is left out (plan_path's
    plan, bit for bit), one exactly the margin inside is kept, and the rings go out no further than that."""
    from drone_lab.teaming import Footprint, compute_traversability, plan_approach, plan_path
    from drone_lab.teaming.approach import ApproachCfg

    g = _grid(24.0, 16.0)
    centre = np.array([12.0, 8.0])
    pin = Footprint(12.0, 8.0, 1.2, "person (goal)")
    t = compute_traversability(np.zeros(g.shape), g, _cfg(), footprints=[pin])
    nearest = plan_path(t, (2.0, 2.0), centre, max_goal_snap_m=2.5)
    far = ApproachCfg(stand_off_m=1.25)  # its first ring is 2.45 m from the pin, 0.05 m inside the goal snap
    assert ApproachCfg().goal_snap_margin_m == 0.25 and nearest.success
    assert _same_plan(plan_approach(t, (2.0, 2.0), pin, cfg=far), nearest)
    edge = plan_approach(t, (2.0, 2.0), pin, cfg=replace(far, goal_snap_margin_m=0.0)).approach
    assert edge is not None and abs(np.linalg.norm(edge.stop_xy - centre) - 2.45) < 1e-9
    kept = plan_approach(t, (2.0, 2.0), pin, cfg=ApproachCfg(stand_off_m=1.05)).approach  # 2.25 m: the margin exactly
    assert kept is not None and abs(np.linalg.norm(kept.stop_xy - centre) - 2.25) < 1e-9

    # a standing person's pin at the bottom of a 15 deg pit 1.7 m in radius: the stops of the first ring, 1.2 m from
    # the pin, fall towards the person; those of the next one, 2.2 m from it on flat ground, are taken while they
    # keep the margin, and with a goal snap of 2.4 m they do not
    xx, yy = _centres(g)
    z = math.tan(math.radians(15.0)) * np.clip(np.hypot(xx - 12.0, yy - 8.0), 0.0, 1.7)
    standing = Footprint(12.0, 8.0, 0.7, "person (goal)")
    pit = compute_traversability(z, g, _cfg(), footprints=[standing])
    rings = ApproachCfg(stand_off_m=0.5, ring_step_m=1.0)
    second = plan_approach(pit, (2.0, 8.0), standing, cfg=rings).approach
    assert second is not None and abs(second.stand_off_m - 1.5) < 1e-9
    assert abs(np.linalg.norm(second.stop_xy - centre) - 2.2) < 1e-9
    near = plan_path(pit, (2.0, 8.0), centre, max_goal_snap_m=2.4)
    assert near.success and _same_plan(plan_approach(pit, (2.0, 8.0), standing, cfg=rings, max_goal_snap_m=2.4), near)
    loose = plan_approach(pit, (2.0, 8.0), standing, cfg=replace(rings, goal_snap_margin_m=0.0), max_goal_snap_m=2.4)
    assert loose.approach is not None and abs(loose.approach.stand_off_m - 1.5) < 1e-9


def test_stand_off_points_and_distances_to_an_outline():
    from drone_lab.teaming.approach import footprint_distance, stand_off_point

    person = _person(3.0, -2.0, yaw=0.6)
    for bearing in np.radians(np.arange(0.0, 360.0, 15.0)):
        for d in (0.5, 1.0, 1.75):
            p = stand_off_point(person, float(bearing), d)
            assert abs(footprint_distance(person, p[None])[0] - d) < 1e-9
            assert abs(_wrap(math.atan2(p[1] + 2.0, p[0] - 3.0) - bearing)) < 1e-9
    # inside is 0; along the long axis the outline is 0.9 m from the centre, across it 0.3 m
    u, v = np.array([math.cos(0.6), math.sin(0.6)]), np.array([-math.sin(0.6), math.cos(0.6)])
    pts = np.array([[3.0, -2.0], [3.0, -2.0] + 1.4 * u, [3.0, -2.0] + 0.8 * v])
    assert np.allclose(footprint_distance(person, pts), [0.0, 0.5, 0.5])


def test_side_cost():
    from drone_lab.teaming import Footprint
    from drone_lab.teaming.approach import side_cost

    lying = _person(0.0, 0.0, yaw=math.pi / 2)  # along y
    circle = Footprint(0.0, 0.0, 1.2, "person (goal)")
    face = (0.0, 1.0)
    assert abs(side_cost(math.pi / 2, circle, face)) < 1e-12  # in front of the face
    assert abs(side_cost(-math.pi / 2, circle, face) - 1.0) < 1e-12  # behind the head
    assert abs(side_cost(0.0, circle, face) - 0.5) < 1e-12
    assert abs(side_cost(0.0, lying)) < 1e-12 and abs(side_cost(math.pi, lying)) < 1e-12  # beside the body
    assert abs(side_cost(math.pi / 2, lying) - 1.0) < 1e-12  # at the head or the feet
    assert abs(side_cost(math.pi / 4, lying) - 0.5) < 1e-12
    assert side_cost(1.0, circle) == 0.0  # a drone pin: every side alike


def test_settings_and_their_json():
    from drone_lab.teaming.approach import ApproachCfg

    d = ApproachCfg().to_dict()
    assert json.loads(json.dumps(d)) == d
    assert (d["stand_off_m"], d["leg_m"], d["leg_max_m"], d["leg_min_m"], d["w_side"]) == (1.0, 2.0, 4.0, 0.8, 5.0)
    assert d["leg_m"] == d["goal_slowdown_m"] + d["lookahead_m"]
    assert replace(ApproachCfg(), stand_off_m=0.7).to_dict()["stand_off_m"] == 0.7


if __name__ == "__main__":
    main_for(globals(), "test_teaming_approach")
