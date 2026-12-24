"""Planning again on the robot's own map: what triggers it, and robots that walk around what the drone missed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _planning import grid_of
from _world import Walker, World, flat
from drone_lab.mapping import MeshHeightQuery
from drone_lab.paths import cumulative_length
from drone_lab.teaming.approach import Approach
from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower
from drone_lab.teaming.inputs import (
    DEFAULT_FOOTPRINT_RADII,
    footprints_from_pins,
    ground_truth_elevation,
    pins_from_data,
)
from drone_lab.teaming.online_map import RobotMap
from drone_lab.teaming.outcome import CONTACT_DISTANCE_M, closest_approach, object_outlines
from drone_lab.teaming.planner import PlanResult, plan_path
from drone_lab.teaming.polyline import path_cost
from drone_lab.teaming.replan import ReplanCfg, Replanner, route_cost_profile
from drone_lab.teaming.robots import ROBOTS
from drone_lab.teaming.traversability import IncrementalTraversability, TraversabilityCfg, compute_traversability

START, GOAL = (2.0, 5.0), (14.0, 5.0)
BOX = (7.0, 8.0, 4.5, 5.5)  # x0, x1, y0, y1: on the straight line between them, 5 m from the start
LEG_M = 2.0  # final leg of the routes of _plan_with_leg


def _site():
    """16 m x 10 m of flat ground as the drone saw it, and the straight 12 m route on it."""
    grid, x, _ = grid_of(16.0, 10.0)
    cfg = TraversabilityCfg(footprint_radius_m=0.45, robot_radius_m=0.45, max_step_m=0.15)
    inc = IncrementalTraversability(np.zeros_like(x), grid, cfg)
    plan = plan_path(inc.map, START, GOAL)
    assert plan.success and abs(plan.length_m - 12.0) < 1e-6
    return inc, plan.path_xy


def _replanner(inc, route, plan_fn=None, final_leg_m=0.0, **cfg):
    """A replanner that acts on its first bad check, unless ``cfg`` says otherwise."""
    cfg = ReplanCfg(**({"confirmations": 1, "min_interval_s": 0.0} | cfg))
    return Replanner(inc.map, route, GOAL, cfg, plan_fn, final_leg_m)


def _box_cells(grid, box=BOX):
    x, y = np.meshgrid(*grid.cell_centers())
    x0, x1, y0, y1 = box
    return (x > x0) & (x < x1) & (y > y0) & (y < y1)


def _distance_to_box(xy):
    x0, x1, y0, y1 = BOX
    dx = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0.0)
    return np.hypot(dx, dy)


def test_route_cost_profile():
    inc, route = _site()
    cost, blocked = route_cost_profile(inc.map, route)
    assert cost.shape == blocked.shape == (len(route),) and not blocked.any()
    assert np.all(np.diff(cost) > 0) and abs(cost[-1] - path_cost(inc.map, route)) < 1e-6
    assert abs(cost[-1] - 12.0) < 1e-6
    inc.update(obstacles=_box_cells(inc.map.grid))
    cost, blocked = route_cost_profile(inc.map, route)
    assert blocked.any() and _distance_to_box(route[blocked]).max() < 0.45 + 0.25  # the inflated box
    assert np.isfinite(cost).all()
    cost, blocked = route_cost_profile(inc.map, route[:1])
    assert cost.tolist() == [0.0] and blocked.tolist() == [False]


def test_a_blocked_route_ahead_is_planned_again():
    inc, route = _site()
    grid = inc.map.grid
    rp = _replanner(inc, route, confirmations=2, min_interval_s=2.0)
    assert rp.step(START, 0.0, 0.0) is None and rp.check(0.0) == ("", None, 1.0)
    inc.update(obstacles=_box_cells(grid))
    reason, blocked_at, _ = rp.check(0.0)
    assert reason == "blocked" and 4.0 < blocked_at < 5.0
    assert rp.step(START, 0.0, 1.0) is None and not rp.events
    new = rp.step(START, 0.0, 1.2)
    assert new is not None and new.success and rp.replans == 1

    event = rp.events[0]
    assert event.reason == "blocked" and event.success and event.xy == START and 4.0 < event.blocked_at_m < 5.0
    record = event.to_dict()
    assert record["reason"] == "blocked" and record["success"] and record["length_m"] == round(new.length_m, 2)

    assert np.array_equal(rp.route_xy, new.path_xy) and new.length_m > 12.2
    assert np.isfinite(inc.map.sample(inc.map.cost, new.path_xy)).all()
    assert _distance_to_box(new.path_xy).min() >= 0.45 - math.sqrt(2.0) * grid.resolution
    assert rp.check(0.0)[0] == ""


def test_a_corner_the_route_clipped_when_planned_does_not_block_it():
    inc, route = _site()
    clipped = _box_cells(inc.map.grid, (5.0, 5.3, 4.9, 5.1))
    inc.update(obstacles=clipped)
    rp = _replanner(inc, route)
    assert rp.check(0.0)[0] == ""
    assert rp.step(START, 0.0, 0.0) is None and not rp.events
    inc.update(obstacles=clipped | _box_cells(inc.map.grid))
    assert rp.check(0.0)[0] == "blocked"


def test_nothing_is_planned_for_an_obstacle_beyond_the_horizon():
    inc, route = _site()
    rp = _replanner(inc, route, horizon_m=3.0)
    inc.update(obstacles=_box_cells(inc.map.grid))
    for t in range(5):
        assert rp.step(START, 0.0, float(t)) is None
    assert rp.check(2.0)[0] == "blocked"


def test_nothing_is_planned_over_the_end_of_the_route():
    inc, route = _site()
    last_metre = _replanner(inc, route)
    with_leg = _replanner(inc, route, final_leg_m=2.5)
    assert (last_metre.final_leg_m, last_metre.final_zone_m) == (0.0, 1.0)
    assert (with_leg.final_leg_m, with_leg.final_zone_m) == (2.5, 2.5)
    inc.update(obstacles=_box_cells(inc.map.grid, (13.5, 13.9, 4.8, 5.2)))

    assert last_metre.check(11.2)[0] == "blocked"
    assert last_metre.step((13.2, 5.0), 11.2, 5.0) is None and not last_metre.events

    # 2.2 m before the end: on the leg, but not on the last metre
    assert with_leg.check(9.8)[0] == "blocked"
    assert with_leg.step((11.8, 5.0), 9.8, 1.0) is None and not with_leg.events
    assert last_metre.step((11.8, 5.0), 9.8, 1.0) is not None

    new = with_leg.step((11.0, 5.0), 9.0, 2.0)  # before the leg
    assert new is not None and new.approach is None and (with_leg.final_leg_m, with_leg.final_zone_m) == (0.0, 1.0)


def test_it_takes_several_checks_in_a_row_and_time_between_two_plans():
    inc, route = _site()
    grid = inc.map.grid
    box, nothing = _box_cells(grid), np.zeros(grid.shape, dtype=bool)
    rp = _replanner(inc, route, confirmations=3, min_interval_s=5.0)
    inc.update(obstacles=box)
    assert rp.step(START, 0.0, 0.0) is None and rp.step(START, 0.0, 0.2) is None
    inc.update(obstacles=nothing)  # a clean check starts the count again
    assert rp.step(START, 0.0, 0.4) is None
    inc.update(obstacles=box)
    assert rp.step(START, 0.0, 0.6) is None and rp.step(START, 0.0, 0.8) is None
    assert rp.step(START, 0.0, 1.0) is not None and rp.replans == 1

    x, y = rp.route_xy[np.argmax(np.abs(rp.route_xy[:, 1] - 5.0))]
    inc.update(obstacles=box | _box_cells(grid, (x - 0.3, x + 0.3, y - 0.3, y + 0.3)))  # on the way round the box
    for t in (1.2, 1.4, 1.6, 2.0, 5.9):
        assert rp.step(START, 0.0, t) is None
    assert rp.step(START, 0.0, 6.1) is not None and rp.replans == 2


def test_a_costlier_route_is_planned_again():
    inc, route = _site()
    rp = _replanner(inc, route, cost_increase=0.5)
    inc.map.cost[np.isfinite(inc.map.cost)] *= 1.1
    reason, _, ratio = rp.check(0.0)
    assert reason == "" and abs(ratio - 1.1) < 1e-6 and rp.step(START, 0.0, 0.0) is None
    inc.map.cost[np.isfinite(inc.map.cost)] *= 1.5
    reason, _, ratio = rp.check(0.0)
    assert reason == "costlier" and abs(ratio - 1.65) < 1e-6
    assert rp.step(START, 0.0, 0.0) is not None
    assert rp.events[0].reason == "costlier" and abs(rp.events[0].cost_ratio - 1.65) < 1e-6


def test_a_failed_plan_keeps_the_route():
    inc, route = _site()
    rp = _replanner(inc, route, min_interval_s=2.0)
    inc.update(obstacles=_box_cells(inc.map.grid, (7.0, 8.0, -1.0, 11.0)))  # a wall across the site
    assert rp.step(START, 0.0, 1.0) is None
    assert rp.replans == 0 and len(rp.events) == 1 and not rp.events[0].success
    assert rp.events[0].message and np.array_equal(rp.route_xy, route)
    assert rp.step(START, 0.0, 2.5) is None and len(rp.events) == 1  # too soon, also after a failure
    assert rp.step(START, 0.0, 3.1) is None and len(rp.events) == 2


def _plan_with_leg(tmap, start_xy):
    """A* to 3 m before the goal, then a straight leg along x, as if to a stop 1 m before a person there."""
    plan = plan_path(tmap, start_xy, (11.0, 5.0), max_goal_snap_m=0.5)
    if plan.success:
        start = plan.path_xy[-1]
        leg = start + np.outer(np.arange(1, 21) * (LEG_M / 20), (1.0, 0.0))
        plan.path_xy = np.vstack([plan.path_xy, leg])
        plan.approach = Approach(leg[-1], 0.0, start, LEG_M, 180.0, 1.0, 0.0)
    return plan


def test_by_default_a_new_route_goes_to_the_goal():
    inc, route = _site()
    rp = _replanner(inc, route, max_start_snap_m=1.5, max_goal_snap_m=2.0)
    inc.update(obstacles=_box_cells(inc.map.grid))
    new = rp.step(START, 0.0, 0.0)
    same = plan_path(inc.map, START, GOAL, max_start_snap_m=1.5, max_goal_snap_m=2.0)
    assert np.array_equal(new.path_xy, same.path_xy) and new.message == same.message
    assert rp.final_leg_m == 0.0


def test_a_new_route_comes_from_the_planner_given():
    inc, route = _site()
    grid = inc.map.grid
    calls = []

    def planner(tmap, start_xy):
        calls.append((tmap, start_xy.tolist()))
        return _plan_with_leg(tmap, start_xy)

    rp = _replanner(inc, route, planner)
    inc.update(obstacles=_box_cells(grid))
    new = rp.step(START, 0.0, 0.0)
    assert len(calls) == 1 and calls[0][0] is inc.map and calls[0][1] == [2.0, 5.0]
    assert np.array_equal(rp.route_xy, new.path_xy) and rp.replans == 1
    leg = rp.route_xy[-21:]
    assert np.allclose(leg[:, 1], leg[0, 1]) and abs(leg[-1, 0] - leg[0, 0] - LEG_M) < 1e-9
    assert rp.final_leg_m == LEG_M and rp.final_zone_m == LEG_M
    assert rp.events[0].length_m == new.length_m and rp.check(0.0)[0] == ""

    # a plan of the caller's that fails keeps the route and its leg
    rp.plan_fn = lambda tmap, start_xy: PlanResult(False, "boxed in", start_xy, rp.goal_xy)
    inc.update(obstacles=_box_cells(grid) | _box_cells(grid, (10.5, 11.5, 4.5, 6.0)))
    assert rp.check(6.0)[0] == "blocked" and rp.step((8.0, 6.0), 6.0, 1.0) is None
    assert np.array_equal(rp.route_xy, new.path_xy) and rp.final_leg_m == LEG_M
    assert rp.events[-1].message == "boxed in" and not rp.events[-1].success


def _walk(world, inc, route, goal, replan, plan_fn=None):
    """A robot follows ``route`` for up to 40 s. With ``replan`` it maps with a range sensor every 0.2 s and plans
    again. Returns ``(arrived, walked (N, 2), replanner, its map)``."""
    dt = 0.02
    rmap = RobotMap(inc.map.grid, inc.elevation)
    rp = Replanner(inc.map, route, goal, plan_fn=plan_fn)
    follower = PurePursuitFollower(route, FollowerCfg())
    heading = route[min(5, len(route) - 1)] - route[0]
    robot = Walker(route[0].copy(), math.atan2(heading[1], heading[0]))
    walked = [robot.xy]
    for step in range(2000):
        out = follower.compute(robot.xy[0], robot.xy[1], robot.yaw)
        if out.done:
            return True, np.array(walked), rp, rmap
        robot.step((out.vx, out.vy, out.wz), dt)
        walked.append(robot.xy)
        if replan and step % 10 == 0:
            ground = float(world.terrain(robot.xy[:1], robot.xy[1:])[0])
            rmap.add_hits(world.lidar(np.array([*robot.xy, ground + 0.6])), robot.xy)
            inc.update(rmap.elevation(), rmap.obstacles(), tolerance_m=rmap.cfg.elevation_tolerance_m)
            new = rp.step(robot.xy, follower.progress, (step + 1) * dt)
            if new is not None:
                follower = PurePursuitFollower(new.path_xy, FollowerCfg(), rp.final_leg_m)
    return False, np.array(walked), rp, rmap


def test_a_robot_walks_around_a_box_the_drone_missed():
    world = World(flat, [(*BOX, 0.6)])
    inc, route = _site()
    arrived, walked, rp, _ = _walk(world, inc, route, GOAL, replan=False)
    assert arrived and _distance_to_box(walked).min() == 0.0 and not rp.events  # straight through it

    arrived, walked, rp, rmap = _walk(world, inc, route, GOAL, replan=True)
    assert arrived and rp.replans == 1
    assert _distance_to_box(walked).min() > 0.3  # planned with 0.45 m, but the follower cuts corners a little
    event = rp.events[0]
    assert event.reason == "blocked" and event.t < 2.0 and 4.0 < event.blocked_at_m < 6.0
    assert event.length_m > 14.125 - event.xy[0] + 0.1 and np.array_equal(rp.route_xy[-1], (14.125, 5.125))
    iy, ix = np.nonzero(rmap.robot_obstacles())
    xs, ys = rmap.grid.cell_centers()
    assert len(iy) >= 4 and _distance_to_box(np.column_stack([xs[ix], ys[iy]])).max() < 0.2


def test_a_robot_stops_at_the_end_of_the_leg_of_its_new_route():
    inc, route = _site()
    arrived, walked, rp, _ = _walk(World(flat, [(*BOX, 0.6)]), inc, route, GOAL, replan=True, plan_fn=_plan_with_leg)
    assert arrived and rp.replans >= 1 and all(e.success for e in rp.events) and rp.events[0].reason == "blocked"
    assert rp.final_leg_m == LEG_M
    assert _distance_to_box(walked).min() > 0.3
    along, across = (walked - rp.route_xy[-1]).T
    assert -FollowerCfg().stop_tolerance_m - 0.01 < along[-1] <= 0.0
    assert np.abs(across[along > -0.5]).max() < 0.01


def _demo_world(objects, low, high):
    """The terrain of the demo site between two corners, with every object as a prism and every tree as its trunk."""
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    xs, ys = np.arange(low[0], high[0], 0.05), np.arange(low[1], high[1], 0.05)
    x, y = np.meshgrid(xs, ys)
    heights = MeshHeightQuery(*generate_terrain_mesh(SURVEY_TERRAIN_CFG))(np.column_stack([x.ravel(), y.ravel()]))
    heights = np.nan_to_num(heights, nan=0.0).reshape(x.shape)

    def terrain(x, y):
        ix = np.clip(np.round((np.asarray(x) - xs[0]) / 0.05).astype(int), 0, len(xs) - 1)
        iy = np.clip(np.round((np.asarray(y) - ys[0]) / 0.05).astype(int), 0, len(ys) - 1)
        return heights[iy, ix]

    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    prisms = []
    for o in objects:
        if o["category"] == "tree":  # 0.15 m in radius, 5 m tall
            prisms.append((np.asarray(o["position"][:2]) + 0.15 * circle, o["position"][2] + 5.0))
        elif o["category"] != "landing_pad":
            prisms.append((np.asarray(o["footprint_xy"], dtype=float), float(o["aabb_max"][2])))
    return World(terrain, prisms=prisms)


def test_on_the_demo_site_a_robot_goes_around_a_tree_without_a_pin():
    """The detector never pins trees, and the route to person_01 passes the trunk of tree_01."""
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    z, grid, _ = ground_truth_elevation(0.25)
    objects = scenario_for(SarSiteCfg(seed=0)).ground_truth()["objects"]
    pins = [p for p in pins_from_data(objects) if p.label != "tree"]
    footprints = footprints_from_pins(pins, radii={"person": DEFAULT_FOOTPRINT_RADII["person"]})
    cfg = ROBOTS["custom"].traversability
    person = next(p for p in pins if p.id == "person_01")
    full = plan_path(compute_traversability(z, grid, cfg, footprints), (-23.0, -18.0), person.xy, max_goal_snap_m=2.5)
    assert full.success
    tree = next(o for o in objects if o["name"] == "tree_01")
    trunk = object_outlines([tree])
    assert closest_approach(full.path_xy, trunk)[1] < CONTACT_DISTANCE_M

    # from 8 m before the tree to 6 m after it
    s = cumulative_length(full.path_xy)
    at = s[np.argmin(np.linalg.norm(full.path_xy - np.asarray(tree["position"][:2]), axis=1))]
    route = full.path_xy[np.searchsorted(s, at - 8.0) : np.searchsorted(s, at + 6.0)]
    world = _demo_world(objects, route.min(axis=0) - 9.0, route.max(axis=0) + 9.0)

    inc = IncrementalTraversability(z, grid, cfg, footprints)
    arrived, walked, rp, _ = _walk(world, inc, route, route[-1], replan=False)
    assert arrived and closest_approach(walked, trunk)[1] < CONTACT_DISTANCE_M and not rp.events
    arrived, walked, rp, _ = _walk(world, inc, route, route[-1], replan=True)
    assert arrived and rp.replans >= 1 and rp.events[0].reason == "blocked"
    assert closest_approach(walked, trunk)[1] > 0.3
    assert np.linalg.norm(walked[-1] - route[-1]) < 0.5
