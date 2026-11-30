"""Re-planning when what the robot sees blocks its route.

* the cost profile along a route: the planner's cost, no-go points flagged;
* the triggers: a no-go cell within the horizon (not beyond it), a stretch that got costlier than the threshold
  (not one a little costlier), a few checks in a row, the least time between two plans, nothing over the final
  approach, nor on a final leg longer than that, a failed plan keeps the route;
* the planner of a new route: by default A* to the goal with the snapping limits of the settings, else the
  caller's (``plan_fn``), whose failures keep the route too; a new route ends in the leg of its plan's approach;
* a robot walking on its own map (kinematic robot under the path follower, a ray-marched range sensor, the robot's
  map and the windowed traversability) detours around a box the drone's map does not have, and walks straight
  through it without re-planning; with new routes that end in a straight leg to a stop, its follower gets the leg
  of each and it stops at the line across the leg of its last route;
* the same on the demo site's real terrain and objects: the route to person_01 passes a tree no pin marks (the
  detector never labels trees), and the robot goes around its trunk (needs Isaac Lab's terrain generator; skipped
  without it).

numpy + scipy only (``python tests/test_teaming_replan.py`` or under pytest).
"""

from __future__ import annotations

import math

import numpy as np
from _runner import main_for, require
from _world import Walker, World, flat

BOX = (7.0, 8.0, 4.5, 5.5)
"""Edges (x0, x1, y0, y1) of the box on the straight line from the start to the goal [m]."""


def _site(cfg=None):
    """16 m x 10 m of flat ground in 0.25 m cells; the route from (2, 5) to (14, 5), planned on the drone's map."""
    from drone_lab.mapping import GridSpec
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.traversability import IncrementalTraversability, TraversabilityCfg

    grid = GridSpec(0.0, 0.0, 0.25, 64, 40)
    cfg = cfg or TraversabilityCfg(footprint_radius_m=0.45, robot_radius_m=0.45, max_step_m=0.15)
    z = np.zeros(grid.shape)
    inc = IncrementalTraversability(z, grid, cfg)
    plan = plan_path(inc.map, (2.0, 5.0), (14.0, 5.0))
    assert plan.success and abs(plan.length_m - 12.0) < 1e-6
    return grid, z, inc, plan


def _box_cells(grid, edges=BOX):
    xs, ys = grid.cell_centers()
    x0, x1, y0, y1 = edges
    return ((xs[None, :] > x0) & (xs[None, :] < x1)) & ((ys[:, None] > y0) & (ys[:, None] < y1))


def _distance_to_box(xy, edges=BOX):
    x0, x1, y0, y1 = edges
    dx = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0.0)
    return np.hypot(dx, dy)


def test_route_cost_profile():
    from drone_lab.teaming.planner import path_cost
    from drone_lab.teaming.replan import route_cost_profile

    grid, z, inc, plan = _site()
    cumulative, blocked = route_cost_profile(inc.map, plan.path_xy)
    assert cumulative.shape == blocked.shape == (len(plan.path_xy),) and not blocked.any()
    assert np.all(np.diff(cumulative) > 0) and abs(cumulative[-1] - path_cost(inc.map, plan.path_xy)) < 1e-6
    assert abs(cumulative[-1] - 12.0) < 1e-6  # flat open ground costs 1 per metre
    inc.update(obstacles=_box_cells(grid))
    cumulative, blocked = route_cost_profile(inc.map, plan.path_xy)
    hit = plan.path_xy[blocked]
    assert blocked.any() and _distance_to_box(hit).max() < 0.45 + 0.25  # the box and its inflation
    assert np.isfinite(cumulative).all()  # the no-go steps count as free; the flags say where they are
    one, flags = route_cost_profile(inc.map, plan.path_xy[:1])
    assert one.tolist() == [0.0] and flags.tolist() == [False]


def test_a_blocked_route_ahead_is_planned_again():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(horizon_m=6.0, confirmations=2, min_interval_s=2.0))
    assert rp.step((2.0, 5.0), 0.0, 0.0) is None and rp.check(0.0) == ("", None, 1.0)
    inc.update(obstacles=_box_cells(grid))
    # the box is 5 m ahead of the start: within the horizon
    reason, at, _ = rp.check(0.0)
    assert reason == "blocked" and 4.0 < at < 5.0
    assert rp.step((2.0, 5.0), 0.0, 1.0) is None and not rp.events  # the first check that finds it: wait
    plan2 = rp.step((2.0, 5.0), 0.0, 1.2)  # the second in a row: plan again
    assert plan2 is not None and plan2.success and rp.replans == 1
    event = rp.events[0]
    assert event.reason == "blocked" and event.success and event.xy == (2.0, 5.0) and 4.0 < event.blocked_at_m < 5.0
    assert np.array_equal(rp.route_xy, plan2.path_xy) and plan2.length_m > 12.2
    assert np.isfinite(inc.map.sample(inc.map.cost, plan2.path_xy)).all()
    assert _distance_to_box(plan2.path_xy).min() >= 0.45 - math.sqrt(2.0) * grid.resolution
    assert rp.check(0.0)[0] == ""  # the new route ahead is free
    d = event.to_dict()
    assert d["reason"] == "blocked" and d["success"] and d["length_m"] == round(plan2.length_m, 2)


def test_a_corner_the_route_clipped_when_planned_does_not_count_as_blocked():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    # the route clips a no-go cell already when it is adopted (a smoothed route can cut the corner of one)
    route = plan.path_xy.copy()
    clipped = _box_cells(grid, (5.0, 5.3, 4.9, 5.1))
    inc.update(obstacles=clipped)
    rp = Replanner(inc.map, route, (14.0, 5.0), ReplanCfg(horizon_m=6.0, confirmations=1, min_interval_s=0.0))
    assert rp.check(0.0)[0] == ""  # nothing changed since: no reason to plan again
    assert rp.step((2.0, 5.0), 0.0, 0.0) is None and not rp.events
    # a box the robot sees later still blocks it
    inc.update(obstacles=clipped | _box_cells(grid))
    assert rp.check(0.0)[0] == "blocked"


def test_beyond_the_horizon_and_over_the_final_approach_nothing_happens():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(horizon_m=3.0, confirmations=1, min_interval_s=0.0))
    inc.update(obstacles=_box_cells(grid))
    for t in range(5):  # the box is about 4.6 m ahead: out of the 3 m horizon
        assert rp.step((2.0, 5.0), 0.0, float(t)) is None
    assert rp.check(2.0)[0] == "blocked"  # 2 m further on, it is within it
    # an obstacle on the last metre of the route: the robot is stopping there, no new plan
    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(horizon_m=6.0, confirmations=1, final_approach_m=1.0))
    inc.update(obstacles=_box_cells(grid, (13.5, 13.9, 4.8, 5.2)))
    assert rp.check(11.2)[0] == "blocked"
    assert rp.step((13.2, 5.0), 11.2, 5.0) is None and not rp.events


def test_on_a_final_leg_nothing_is_planned_again():
    """A route that ends in a 2.5 m leg, an obstacle on the leg: once the robot is on the leg (it faces the person
    there) it plans no more, though the last metre alone would let it; before the leg it plans as before. A new route
    without an approach has no leg, and its last metre is all that is kept again."""
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    cfg = ReplanCfg(horizon_m=6.0, confirmations=1, min_interval_s=0.0, final_approach_m=1.0)
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), cfg, final_leg_m=2.5)
    plain = Replanner(inc.map, plan.path_xy, (14.0, 5.0), cfg)
    assert (rp.final_leg_m, rp.final_zone_m, plain.final_leg_m, plain.final_zone_m) == (2.5, 2.5, 0.0, 1.0)
    inc.update(obstacles=_box_cells(grid, (13.5, 13.9, 4.8, 5.2)))
    assert rp.check(9.8)[0] == "blocked"
    assert rp.step((11.8, 5.0), 9.8, 1.0) is None and not rp.events  # 2.2 m to go: on the leg
    assert plain.step((11.8, 5.0), 9.8, 1.0) is not None  # the same place without a leg: outside the last metre
    new = rp.step((11.0, 5.0), 9.0, 2.0)  # 3 m to go: before the leg
    assert new is not None and new.approach is None and (rp.final_leg_m, rp.final_zone_m) == (0.0, 1.0)


def test_rate_limit_and_hysteresis():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(confirmations=3, min_interval_s=5.0))
    inc.update(obstacles=_box_cells(grid))
    assert rp.step((2.0, 5.0), 0.0, 0.0) is None and rp.step((2.0, 5.0), 0.0, 0.2) is None
    inc.update(obstacles=np.zeros(grid.shape, dtype=bool))  # the box was a glitch: one clean check resets the count
    assert rp.step((2.0, 5.0), 0.0, 0.4) is None
    inc.update(obstacles=_box_cells(grid))
    assert rp.step((2.0, 5.0), 0.0, 0.6) is None and rp.step((2.0, 5.0), 0.0, 0.8) is None
    assert rp.step((2.0, 5.0), 0.0, 1.0) is not None and rp.replans == 1  # three in a row
    # a second box across the new route: the robot must wait 5 s after its last plan
    route = rp.route_xy
    detour = route[np.argmax(np.abs(route[:, 1] - 5.0))]
    second = _box_cells(grid) | _box_cells(grid, (detour[0] - 0.3, detour[0] + 0.3, detour[1] - 0.3, detour[1] + 0.3))
    inc.update(obstacles=second)
    for t in (1.2, 1.4, 1.6, 2.0, 5.9):
        assert rp.step((2.0, 5.0), 0.0, t) is None
    assert rp.step((2.0, 5.0), 0.0, 6.1) is not None and rp.replans == 2


def test_a_costlier_route_is_planned_again():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    # the whole cost map 10 % dearer: below the threshold of 50 %
    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(horizon_m=6.0, cost_increase=0.5, confirmations=1))
    inc.map.cost[np.isfinite(inc.map.cost)] *= 1.1
    reason, _, ratio = rp.check(0.0)
    assert reason == "" and abs(ratio - 1.1) < 1e-6 and rp.step((2.0, 5.0), 0.0, 0.0) is None
    inc.map.cost[np.isfinite(inc.map.cost)] *= 1.5  # now 65 % more
    reason, _, ratio = rp.check(0.0)
    assert reason == "costlier" and abs(ratio - 1.65) < 1e-6
    plan2 = rp.step((2.0, 5.0), 0.0, 0.0)
    assert plan2 is not None and rp.events[0].reason == "costlier" and abs(rp.events[0].cost_ratio - 1.65) < 1e-6


def test_a_failed_plan_keeps_the_route():
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), ReplanCfg(confirmations=1, min_interval_s=2.0))
    wall = _box_cells(grid, (7.0, 8.0, -1.0, 11.0))  # a wall across the whole site
    inc.update(obstacles=wall)
    assert rp.step((2.0, 5.0), 0.0, 1.0) is None
    assert rp.replans == 0 and len(rp.events) == 1 and not rp.events[0].success
    assert rp.events[0].message and np.array_equal(rp.route_xy, plan.path_xy)
    assert rp.step((2.0, 5.0), 0.0, 2.5) is None and len(rp.events) == 1  # rate-limited, also after a failure
    assert rp.step((2.0, 5.0), 0.0, 3.1) is None and len(rp.events) == 2


LEG_M = 2.0
"""Final leg of the routes of :func:`_plan_with_leg` [m]."""


def _plan_with_leg(tmap, start_xy):
    """A* to 3 m short of the person at (14, 5), then a straight :data:`LEG_M` leg along +x to a stop about 1 m short
    of them, which the plan's approach describes: the shape of a route that ends in an approach to the person."""
    from drone_lab.teaming.approach import Approach
    from drone_lab.teaming.planner import plan_path

    plan = plan_path(tmap, start_xy, (11.0, 5.0), max_goal_snap_m=0.5)
    if plan.success:
        start = plan.path_xy[-1]
        leg = start + np.outer(np.arange(1, 21) * (LEG_M / 20), (1.0, 0.0))
        plan.path_xy = np.vstack([plan.path_xy, leg])
        plan.approach = Approach(leg[-1], 0.0, start, LEG_M, 180.0, 1.0, 0.0)
    return plan


def test_a_new_route_comes_from_the_planner_given():
    from drone_lab.teaming.planner import PlanResult, plan_path
    from drone_lab.teaming.replan import ReplanCfg, Replanner

    cfg = ReplanCfg(confirmations=1, min_interval_s=0.0, max_start_snap_m=1.5, max_goal_snap_m=2.0)
    # by default: A* from the robot to the goal, with the snapping limits of the settings
    grid, z, inc, plan = _site()
    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), cfg)
    inc.update(obstacles=_box_cells(grid))
    new = rp.step((2.0, 5.0), 0.0, 0.0)
    same = plan_path(inc.map, (2.0, 5.0), (14.0, 5.0), max_start_snap_m=1.5, max_goal_snap_m=2.0)
    assert new is not None and np.array_equal(new.path_xy, same.path_xy) and new.message == same.message
    assert rp.final_leg_m == 0.0

    # the caller's planner: it gets the robot's map and where the robot is, and its route is the new one, with the
    # leg of its approach
    grid, z, inc, plan = _site()
    calls = []

    def planner(tmap, start_xy):
        calls.append((tmap, np.array(start_xy)))
        return _plan_with_leg(tmap, start_xy)

    rp = Replanner(inc.map, plan.path_xy, (14.0, 5.0), cfg, plan_fn=planner)
    inc.update(obstacles=_box_cells(grid))
    new = rp.step((2.0, 5.0), 0.0, 0.0)
    assert len(calls) == 1 and calls[0][0] is inc.map and calls[0][1].tolist() == [2.0, 5.0]
    assert new is not None and np.array_equal(rp.route_xy, new.path_xy) and rp.replans == 1
    leg = rp.route_xy[-21:]
    assert np.allclose(leg[:, 1], leg[0, 1]) and abs(leg[-1, 0] - leg[0, 0] - LEG_M) < 1e-9
    assert rp.final_leg_m == LEG_M and rp.final_zone_m == LEG_M
    assert rp.events[0].length_m == new.length_m and rp.check(0.0)[0] == ""
    # a plan of the caller's that fails keeps the route and its leg, as one of A* does (a second box across the leg's
    # start, seen from 6 m along the new route)
    route = rp.route_xy.copy()
    rp.plan_fn = lambda tmap, start_xy: PlanResult(False, "boxed in", np.asarray(start_xy), rp.goal_xy)
    inc.update(obstacles=_box_cells(grid) | _box_cells(grid, (10.5, 11.5, 4.5, 6.0)))
    assert rp.check(6.0)[0] == "blocked" and rp.step((8.0, 6.0), 6.0, 1.0) is None
    assert np.array_equal(rp.route_xy, route) and rp.events[-1].message == "boxed in" and not rp.events[-1].success
    assert rp.final_leg_m == LEG_M


def _walk_route(world, grid, z, tcfg, footprints, route, goal, replan: bool, steps: int = 2000, plan_fn=None):
    """A robot walks ``route`` on the drone's map ``z``, sensing with a range sensor on its back (0.6 m above the
    ground) every 0.2 s; with ``replan`` it maps and plans again, with ``plan_fn`` when given (see
    :class:`Replanner`), and the follower of each new route gets the straight leg the route ends in
    (:attr:`Replanner.final_leg_m`, from its plan's approach). Returns ``(reached, walked (N, 2), replanner,
    map)``."""
    from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower
    from drone_lab.teaming.online_map import RobotMap, RobotMapCfg
    from drone_lab.teaming.replan import ReplanCfg, Replanner
    from drone_lab.teaming.traversability import IncrementalTraversability

    inc = IncrementalTraversability(z, grid, tcfg, footprints)
    rmap = RobotMap(grid, z, None, RobotMapCfg())
    rp = Replanner(inc.map, route, goal, ReplanCfg(), plan_fn)
    follower = PurePursuitFollower(route, FollowerCfg())
    heading = route[min(5, len(route) - 1)] - route[0]
    robot = Walker(np.array(route[0], dtype=float), math.atan2(heading[1], heading[0]))
    walked = [robot.xy.copy()]
    for step in range(steps):
        out = follower.compute(robot.xy[0], robot.xy[1], robot.yaw)
        if out.done:
            return True, np.array(walked), rp, rmap
        robot.step((out.vx, out.vy, out.wz), 0.02)
        walked.append(robot.xy.copy())
        if replan and step % 10 == 0:
            ground = float(world.terrain(np.array([robot.xy[0]]), np.array([robot.xy[1]]))[0])
            rmap.add_hits(world.lidar(np.array([*robot.xy, ground + 0.6])), robot.xy)
            inc.update(rmap.elevation(), rmap.obstacles(), tolerance_m=rmap.cfg.elevation_tolerance_m)
            new = rp.step(robot.xy, follower.progress, (step + 1) * 0.02)
            if new is not None:
                follower = PurePursuitFollower(new.path_xy, FollowerCfg(), rp.final_leg_m)
    return False, np.array(walked), rp, rmap


def _walk(replan: bool):
    """A robot walks the planned route on flat ground with an unpinned 0.6 m box on it. Returns ``(reached, closest
    distance to the box [m], replanner, map)``."""
    grid, z, inc, plan = _site()
    world = World(flat, [(*BOX, 0.6)])
    reached, walked, rp, rmap = _walk_route(world, grid, z, inc.map.cfg, [], plan.path_xy, (14.0, 5.0), replan)
    return reached, float(_distance_to_box(walked).min()), rp, rmap


def test_a_robot_detours_around_a_box_the_drone_map_missed():
    reached, closest, rp, _ = _walk(replan=False)
    assert reached and closest == 0.0 and not rp.events  # straight through the box
    reached, closest, rp, rmap = _walk(replan=True)
    assert reached and rp.replans == 1
    assert closest > 0.3  # the robot centre kept clear (0.45 m planned; the follower cuts corners a little)
    event = rp.events[0]
    assert event.reason == "blocked" and event.t < 2.0 and 4.0 < event.blocked_at_m < 6.0  # seen from 5 m away
    assert event.length_m > 14.125 - event.xy[0] + 0.1 and np.array_equal(rp.route_xy[-1], (14.125, 5.125))
    found = rmap.robot_obstacles()
    xs, ys = rmap.grid.cell_centers()
    iy, ix = np.nonzero(found)
    assert found.sum() >= 4 and np.all(_distance_to_box(np.column_stack([xs[ix], ys[iy]])) < 0.2)  # the box only


def test_a_new_route_with_a_final_leg_stops_the_robot_at_the_line_across_it():
    """The robot plans again around the box with :func:`_plan_with_leg` (once it sees the box, and again whenever the
    route ahead gets blocked or costlier) and hands each new route's leg to its follower: it walks the last leg on its
    line and stops at the line across its end."""
    from drone_lab.teaming.follower import FollowerCfg

    grid, z, inc, plan = _site()
    world = World(flat, [(*BOX, 0.6)])
    reached, walked, rp, _ = _walk_route(
        world, grid, z, inc.map.cfg, [], plan.path_xy, (14.0, 5.0), True, plan_fn=_plan_with_leg
    )
    assert reached and rp.replans >= 1 and all(e.success for e in rp.events) and rp.events[0].reason == "blocked"
    assert rp.final_leg_m == LEG_M
    assert _distance_to_box(walked).min() > 0.3
    stop = rp.route_xy[-1]
    along, across = walked[:, 0] - stop[0], walked[:, 1] - stop[1]
    assert -FollowerCfg().stop_tolerance_m - 0.01 < along[-1] <= 0.0, along[-1]
    assert np.abs(across[along > -0.5]).max() < 0.01  # the last half metre on the leg's line


def test_on_the_demo_site_a_robot_goes_around_the_tree_no_pin_marks():
    """Site 0's ground truth without its trees (the detector never pins one): the route to person_01 passes the trunk
    of tree_01. On the real terrain, with the site's objects (each its footprint up to its top, a tree its trunk), the
    robot sees the trunk and goes around it; without re-planning it walks into it."""
    require("isaaclab")
    require("trimesh")
    from drone_lab.mapping import MeshHeightQuery
    from drone_lab.sar.scene import SarSiteCfg, scenario_for
    from drone_lab.teaming.inputs import (
        DEFAULT_FOOTPRINT_RADII,
        footprints_from_pins,
        ground_truth_elevation,
        pins_from_data,
    )
    from drone_lab.teaming.outcome import CONTACT_DISTANCE_M, closest_approach, object_outlines
    from drone_lab.teaming.planner import plan_path
    from drone_lab.teaming.robots import ROBOTS
    from drone_lab.teaming.traversability import compute_traversability
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh

    z, grid, _ = ground_truth_elevation(0.25)
    objects = scenario_for(SarSiteCfg(seed=0)).ground_truth()["objects"]
    pins = [p for p in pins_from_data(objects) if p.label != "tree"]
    footprints = footprints_from_pins(pins, radii={"person": DEFAULT_FOOTPRINT_RADII["person"]})
    tcfg = ROBOTS["custom"].traversability
    person = next(p for p in pins if p.id == "person_01")
    full = plan_path(compute_traversability(z, grid, tcfg, footprints), (-23.0, -18.0), person.xy, max_goal_snap_m=2.5)
    assert full.success
    tree = next(o for o in objects if o["name"] == "tree_01")
    trunk = [o for o in object_outlines([tree])]
    assert closest_approach(full.path_xy, trunk)[1] < CONTACT_DISTANCE_M  # it brushes the trunk
    # the stretch of the route from 8 m before the tree to 6 m after it
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(full.path_xy, axis=0), axis=1))])
    at = s[np.argmin(np.linalg.norm(full.path_xy - np.asarray(tree["position"][:2]), axis=1))]
    route = full.path_xy[np.searchsorted(s, at - 8.0) : np.searchsorted(s, at + 6.0)]
    goal = route[-1]

    # the world around it: the terrain mesh on a 5 cm lattice, every object as its footprint up to its top
    lo, hi = route.min(axis=0) - 9.0, route.max(axis=0) + 9.0
    xs, ys = np.arange(lo[0], hi[0], 0.05), np.arange(lo[1], hi[1], 0.05)
    xx, yy = np.meshgrid(xs, ys)
    heights = MeshHeightQuery(*generate_terrain_mesh(SURVEY_TERRAIN_CFG))(np.column_stack([xx.ravel(), yy.ravel()]))
    heights = np.nan_to_num(heights, nan=0.0).reshape(xx.shape)

    def terrain(x, y):
        ix = np.clip(np.round((np.asarray(x) - xs[0]) / 0.05).astype(int), 0, len(xs) - 1)
        iy = np.clip(np.round((np.asarray(y) - ys[0]) / 0.05).astype(int), 0, len(ys) - 1)
        return heights[iy, ix]

    prisms = []
    for o in objects:
        if o["category"] == "tree":  # the trunk, 0.15 m in radius, 5 m tall
            a = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
            x, y, z0 = o["position"]
            prisms.append((np.column_stack([x + 0.15 * np.cos(a), y + 0.15 * np.sin(a)]), z0 + 5.0))
        elif o["category"] != "landing_pad":
            prisms.append((np.asarray(o["footprint_xy"], dtype=float), float(o["aabb_max"][2])))
    world = World(terrain, prisms=prisms)

    reached, walked, rp, _ = _walk_route(world, grid, z, tcfg, footprints, route, goal, replan=False)
    assert reached and closest_approach(walked, trunk)[1] < CONTACT_DISTANCE_M and not rp.events
    reached, walked, rp, rmap = _walk_route(world, grid, z, tcfg, footprints, route, goal, replan=True)
    assert reached and rp.replans >= 1 and rp.events[0].reason == "blocked"
    assert closest_approach(walked, trunk)[1] > 0.3
    assert np.linalg.norm(walked[-1] - goal) < 0.5


if __name__ == "__main__":
    main_for(globals(), "test_teaming_replan")
