"""The stop beside a person: its side, the straight leg to it and the rules that refuse a stop."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from _planning import grid_of
from drone_lab.paths import cumulative_length
from drone_lab.teaming.approach import (
    ApproachCfg,
    _max_slope_near,
    _turn_onto,
    footprint_distance,
    plan_approach,
    side_cost,
    stand_off_point,
)
from drone_lab.teaming.localization import wrap_angle
from drone_lab.teaming.planner import cost_to_come, plan_path
from drone_lab.teaming.polyline import path_cost, steps
from drone_lab.teaming.traversability import Footprint, TraversabilityCfg, compute_traversability

CENTRE = (12.0, 8.0)  # of the 24 m x 16 m maps, where the person is
CUSTOM = TraversabilityCfg(  # the limits of the custom quadruped
    max_slope_deg=23.0,
    max_step_m=0.15,
    max_roughness_m=0.05,
    footprint_radius_m=0.45,
    robot_radius_m=0.45,
    w_cross_slope=6.0,
)
DEFAULTS = ApproachCfg()


def _person(x, y, length=1.8, width=0.6, yaw=0.0):
    """The outline of a person, by default of one lying along x."""
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(a * length / 2, b * width / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    outline = tuple((x + c * u - s * v, y + s * u + c * v) for u, v in corners)
    return Footprint(x, y, math.hypot(length, width) / 2, "person", polygon=outline)


def _flat_map(person):
    grid, x, _ = grid_of(24.0, 16.0)
    return compute_traversability(np.zeros_like(x), grid, CUSTOM, footprints=[person])


def _pit_map(person, wall_deg, inner_m, outer_m, height_m=16.0):
    """Flat ground with a conical pit around the person: its wall rises from ``inner_m`` to ``outer_m``."""
    grid, x, y = grid_of(24.0, height_m)
    r = np.hypot(x - person.x, y - person.y)
    z = math.tan(math.radians(wall_deg)) * np.clip(r - inner_m, 0.0, outer_m - inner_m)
    return compute_traversability(z, grid, CUSTOM, footprints=[person])


def _to_go(plan):
    """Distance from each point of the route to its end."""
    s = cumulative_length(plan.path_xy)
    return s[-1] - s


def _off_the_leg(plan):
    """Distance of the leg's points from the straight line through the stop."""
    a = plan.approach
    leg = plan.path_xy[_to_go(plan) <= a.leg_m + 1e-9]
    return np.abs((leg - a.stop_xy) @ [-math.sin(a.yaw), math.cos(a.yaw)])


def _bearing_error(approach, bearing_rad):
    return abs(wrap_angle(math.radians(approach.bearing_deg) - bearing_rad))


def _assert_same_plan(a, b):
    for name in ("cells", "raw_xy", "shortcut_xy", "path_xy", "path_z"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name
    assert a.to_dict() == b.to_dict()


def test_on_flat_ground_the_robot_stops_beside_the_person_and_faces_them():
    person = _person(*CENTRE)
    t = _flat_map(person)
    plan = plan_approach(t, (2.0, 2.0), person)
    a = plan.approach
    assert plan.success and a is not None and "approach" in plan.message, plan.message
    stop = plan.path_xy[-1]
    assert np.array_equal(stop, a.stop_xy) and np.array_equal(plan.goal_snapped_xy, stop)
    assert abs(footprint_distance(person, stop[None])[0] - 1.0) < 1e-6 and abs(a.stand_off_m - 1.0) < 1e-6
    assert abs(plan.goal_snap_m - np.linalg.norm(stop - CENTRE)) < 1e-12

    to_centre = math.atan2(CENTRE[1] - stop[1], CENTRE[0] - stop[0])
    assert abs(wrap_angle(a.yaw - to_centre)) < 1e-9 and _bearing_error(a, to_centre + math.pi) < 1e-9
    assert a.leg_m == DEFAULTS.leg_m and not a.flaws
    assert len(_off_the_leg(plan)) >= 20 and _off_the_leg(plan).max() < 1e-9
    assert np.allclose(a.leg_start_xy, stop - a.leg_m * np.array([math.cos(a.yaw), math.sin(a.yaw)]))
    assert a.side_cost < 0.3

    assert np.linalg.norm(np.diff(plan.path_xy, axis=0), axis=1).max() <= 0.1 + 1e-9
    assert math.isfinite(plan.path_cost) and abs(plan.path_cost - path_cost(t, plan.path_xy)) < 1e-9
    assert np.array_equal(plan.raw_xy[-2:], np.vstack([a.leg_start_xy, a.stop_xy]))

    summary = json.loads(json.dumps(plan.to_dict()))["approach"]
    assert summary["leg_m"] == 2.0 and summary["flaws"] == []
    assert len(summary["stop_xy"]) == 2 and isinstance(summary["yaw"], float)
    assert plan_path(t, (2.0, 2.0), CENTRE).to_dict()["approach"] is None


def test_the_robot_stops_where_the_person_can_see_it():
    person, face = _person(*CENTRE, length=0.7), (1.0, 0.0)
    t = _flat_map(person)
    front = plan_approach(t, (16.0, 1.0), person, face_xy=face).approach
    nearest = plan_approach(t, (16.0, 1.0), person, face_xy=face, cfg=ApproachCfg(w_side=0.0)).approach
    assert front.side_cost < 0.15 < nearest.side_cost
    assert _bearing_error(front, 0.0) < math.radians(45.0)

    grid, x, y = grid_of(24.0, 16.0)
    wall_in_front = np.where((x > 13.6) & (x < 14.4) & (np.abs(y - 8.0) < 3.0), 1.0, 0.0)
    walled = compute_traversability(wall_in_front, grid, CUSTOM, footprints=[person])
    assert plan_approach(walled, (16.0, 1.0), person, face_xy=face).approach.side_cost >= 0.4


def test_the_turn_onto_the_leg_is_limited():
    """From behind, a stop in front of the face would take a turn of about 180 deg."""
    person, face = _person(*CENTRE, length=0.7), (1.0, 0.0)
    t = _flat_map(person)
    plan = plan_approach(t, (2.0, 8.0), person, face_xy=face)
    a = plan.approach
    assert _bearing_error(a, math.pi) < math.radians(90.0)
    to_leg = plan.path_xy[_to_go(plan) >= a.leg_m - 1e-9]
    assert np.allclose(to_leg[-1], a.leg_start_xy)
    turn = _turn_onto(to_leg, np.array([math.cos(a.yaw), math.sin(a.yaw)]), DEFAULTS.lookahead_m)
    assert turn <= DEFAULTS.max_junction_deg

    # with a weight that makes the front worth the way round, only the turn keeps the robot from it
    heavy = ApproachCfg(w_side=20.0)
    kept = plan_approach(t, (2.0, 8.0), person, face_xy=face, cfg=heavy)
    turned = plan_approach(t, (2.0, 8.0), person, face_xy=face, cfg=replace(heavy, max_junction_deg=180.0))
    assert kept.approach.side_cost > 0.3 and turned.approach.side_cost < 0.05


def test_ground_falling_towards_the_person_is_refused():
    person = _person(*CENTRE)
    t = _pit_map(person, 15.0, 0.0, 5.0)
    plain = plan_path(t, (2.0, 8.0), CENTRE, max_goal_snap_m=2.5)
    plan = plan_approach(t, (2.0, 8.0), person)
    assert plain.success and plan.approach is None
    _assert_same_plan(plan, plain)
    allowed = plan_approach(t, (2.0, 8.0), person, cfg=ApproachCfg(max_descent_deg=20.0))
    assert allowed.approach is not None and allowed.approach.stand_off_m >= 1.0


def test_a_failed_plan_has_no_approach():
    person = _person(*CENTRE)
    plan = plan_approach(_flat_map(person), (-5.0, 8.0), person)
    assert not plan.success and plan.failure == "start_outside" and plan.approach is None


def test_a_steep_start_makes_the_leg_longer():
    """The usual leg would start on the wall of the pit."""
    person = _person(12.0, 10.0)
    t = _pit_map(person, 21.0, 2.4, 3.4, height_m=20.0)
    plan = plan_approach(t, (2.0, 2.0), person)
    a = plan.approach
    assert a is not None and not a.flaws and DEFAULTS.leg_m < a.leg_m <= DEFAULTS.leg_max_m, plan.message
    assert _max_slope_near(t, a.leg_start_xy, DEFAULTS.lookahead_m) < DEFAULTS.turn_slope_deg
    assert t.sample(t.slope_deg, a.stop_xy[None])[0] < 1.0
    assert _off_the_leg(plan).max() < 1e-9


def test_a_leg_does_not_climb_more_steeply_than_the_limit():
    """The person faces a 12 deg ramp just below them, and there is a gentle lane further north."""
    grid, x, y = grid_of(24.0, 16.0)
    steep, gentle = math.tan(math.radians(12.0)), math.tan(math.radians(4.0))
    ramp = steep * np.clip(x - 10.0, 0.0, 2.0)
    lane = np.minimum(gentle * np.clip(x - 10.0, 0.0, None), 2.0 * steep)
    z = np.where(y < 10.0, ramp, lane)
    person, face = _person(13.6, 5.0, length=0.7), (-1.0, 0.0)

    unlimited = compute_traversability(z, grid, CUSTOM, footprints=[person])
    a = plan_approach(unlimited, (2.0, 5.0), person, face_xy=face).approach
    assert _bearing_error(a, math.pi) < 0.2 and a.leg_start_xy[0] < 12.0  # up the ramp

    t = compute_traversability(z, grid, replace(CUSTOM, max_climb_deg=8.0), footprints=[person])
    plan = plan_approach(t, (2.0, 5.0), person, face_xy=face)
    a = plan.approach
    assert a is not None and _bearing_error(a, math.pi) > math.radians(45.0), plan.message
    _, direction = steps(plan.path_xy)
    assert not t.no_climb_at(plan.path_xy[:-1], direction).any()
    assert not t.no_climb_at(plan.path_xy[1:], direction).any()
    iy, ix, _ = t.world_to_cell(*a.leg_start_xy)
    assert math.isfinite(cost_to_come(t, tuple(plan.cells[0]))[iy, ix])


def test_a_drone_pin_gets_a_stop_around_its_circle():
    pin = Footprint(*CENTRE, 1.2, "person (goal)")
    t = _flat_map(pin)
    a = plan_approach(t, (2.0, 2.0), pin).approach
    assert a.side_cost == 0.0
    assert abs(np.linalg.norm(a.stop_xy - CENTRE) - 2.2) < 1e-9 and abs(a.stand_off_m - 1.0) < 1e-9
    assert np.allclose(stand_off_point(pin, math.pi / 2, 1.0), [12.0, 10.2])
    assert plan_approach(t, (2.0, 2.0), pin, max_goal_snap_m=2.1).approach is None


def test_a_stop_keeps_a_margin_inside_the_goal_snap():
    assert DEFAULTS.goal_snap_margin_m == 0.25
    pin = Footprint(*CENTRE, 1.2, "person (goal)")
    t = _flat_map(pin)
    plain = plan_path(t, (2.0, 2.0), CENTRE, max_goal_snap_m=2.5)
    assert plain.success

    too_far = ApproachCfg(stand_off_m=1.25)  # stops 2.45 m from the pin
    _assert_same_plan(plan_approach(t, (2.0, 2.0), pin, cfg=too_far), plain)
    for cfg, distance in ((replace(too_far, goal_snap_margin_m=0.0), 2.45), (ApproachCfg(stand_off_m=1.05), 2.25)):
        stop = plan_approach(t, (2.0, 2.0), pin, cfg=cfg).approach.stop_xy
        assert abs(np.linalg.norm(stop - CENTRE) - distance) < 1e-9


def test_the_next_ring_is_tried_while_it_keeps_the_margin():
    """The first ring of stops, 1.2 m from the pin, lies in a pit. The second, at 2.2 m, is on flat ground."""
    pin = Footprint(*CENTRE, 0.7, "person (goal)")
    t = _pit_map(pin, 15.0, 0.0, 1.7)
    rings = ApproachCfg(stand_off_m=0.5, ring_step_m=1.0)
    second = plan_approach(t, (2.0, 8.0), pin, cfg=rings).approach
    assert abs(second.stand_off_m - 1.5) < 1e-9
    assert abs(np.linalg.norm(second.stop_xy - CENTRE) - 2.2) < 1e-9

    plain = plan_path(t, (2.0, 8.0), CENTRE, max_goal_snap_m=2.4)
    assert plain.success
    _assert_same_plan(plan_approach(t, (2.0, 8.0), pin, cfg=rings, max_goal_snap_m=2.4), plain)
    no_margin = replace(rings, goal_snap_margin_m=0.0)
    second = plan_approach(t, (2.0, 8.0), pin, cfg=no_margin, max_goal_snap_m=2.4).approach
    assert abs(second.stand_off_m - 1.5) < 1e-9


@pytest.mark.parametrize("distance", [0.5, 1.0, 1.75])
def test_stand_off_points_lie_at_their_distance_and_bearing(distance):
    person = _person(3.0, -2.0, yaw=0.6)
    for bearing in np.radians(np.arange(0.0, 360.0, 15.0)):
        p = stand_off_point(person, float(bearing), distance)
        assert abs(footprint_distance(person, p[None])[0] - distance) < 1e-9
        assert abs(wrap_angle(math.atan2(p[1] + 2.0, p[0] - 3.0) - bearing)) < 1e-9


def test_distances_to_an_outline():
    person = _person(3.0, -2.0, yaw=0.6)
    along, across = np.array([math.cos(0.6), math.sin(0.6)]), np.array([-math.sin(0.6), math.cos(0.6)])
    points = np.array([3.0, -2.0]) + [0.0 * along, 1.4 * along, 0.8 * across]
    assert np.allclose(footprint_distance(person, points), [0.0, 0.5, 0.5])


def test_side_cost():
    circle = Footprint(0.0, 0.0, 1.2, "person (goal)")
    face = (0.0, 1.0)
    for bearing, cost in ((math.pi / 2, 0.0), (-math.pi / 2, 1.0), (0.0, 0.5)):
        assert abs(side_cost(bearing, circle, face) - cost) < 1e-12
    lying = _person(0.0, 0.0, yaw=math.pi / 2)
    for bearing, cost in ((0.0, 0.0), (math.pi, 0.0), (math.pi / 2, 1.0), (math.pi / 4, 0.5)):
        assert abs(side_cost(bearing, lying) - cost) < 1e-12
    assert side_cost(1.0, circle) == 0.0


def test_the_default_settings():
    d = DEFAULTS.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert (d["stand_off_m"], d["leg_m"], d["leg_max_m"], d["leg_min_m"], d["w_side"]) == (1.0, 2.0, 4.0, 0.8, 5.0)
    assert d["leg_m"] == d["goal_slowdown_m"] + d["lookahead_m"]
