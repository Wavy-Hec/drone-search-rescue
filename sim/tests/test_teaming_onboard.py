"""The robots' own sensing in a walk: when it runs, where its hits go, its summaries, and walks that rely on it."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from _world import Walker, World, bumps, flat
from drone_lab.mapping import GridSpec
from drone_lab.teaming.approach import footprint_distance, plan_approach
from drone_lab.teaming.follower import FollowerCfg, PurePursuitFollower
from drone_lab.teaming.localization import OdometryDriftCfg
from drone_lab.teaming.onboard import OnboardCfg, OnboardSensing
from drone_lab.teaming.planner import plan_path
from drone_lab.teaming.plots import plot_sensing
from drone_lab.teaming.traversability import Footprint, TraversabilityCfg, compute_traversability

ROBOT = TraversabilityCfg(footprint_radius_m=0.45, robot_radius_m=0.45)


def _sensing(cfg, n=2, terrain=flat, boxes=(), obstacles=False):
    """The onboard sensing of ``n`` robots on a 16 m x 10 m world, and that world; with ``obstacles`` the drone's
    obstacle cells of the ``boxes`` are known."""
    grid = GridSpec(0.0, 0.0, 0.25, 64, 40)
    world = World(terrain, list(boxes))
    sensing = OnboardSensing(
        cfg,
        grid=grid,
        elevation=world.drone_map(grid),
        traversability_cfg=ROBOT,
        footprints=[],
        obstacles=world.drone_obstacles(grid) if obstacles else None,
        route_xy=np.column_stack([np.linspace(2.0, 14.0, 121), np.full(121, 5.0)]),
        goal_xy=(14.0, 5.0),
        num_robots=n,
        step_dt=0.02,
    )
    return sensing, world


def _start(sensing, xy, yaw):
    """The first policy step, the robots standing still."""
    n = len(xy)
    return sensing.follower_pose(xy, yaw, np.ones(n, dtype=bool), np.zeros((n, 2)), np.zeros(n))


def _range_hits(world, xy) -> np.ndarray:
    """One scan of the range sensor 0.6 m above the terrain at ``xy``, in the world frame."""
    origin = np.array([xy[0], xy[1], float(world.terrain(xy[0], xy[1])) + 0.6])
    return world.lidar(origin, channels=16, horizontal_step_deg=3.0, step=0.05)


def _distance_to_box(xy, box) -> np.ndarray:
    """Distance of the points ``(N, 2)`` to the box ``(x0, x1, y0, y1, height)`` [m]."""
    x0, x1, y0, y1, _ = box
    dx = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0.0)
    return np.hypot(dx, dy)


def _box_on_the_path(path, at_m: float) -> tuple:
    """A 1 m box, 0.6 m tall, on the path, ``at_m`` from its start."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    cx, cy = path[int(np.searchsorted(s, at_m))]
    return (cx - 0.5, cx + 0.5, cy - 0.5, cy + 0.5, 0.6)


def _walk(sensing, world, path, yaw=0.0) -> tuple[Walker, PurePursuitFollower, np.ndarray]:
    """One robot walks the path until its follower stops it, at most 60 s, sensing on the way and taking the new
    routes it plans. Returns the robot, its last follower and where it walked."""
    replanner = sensing.robots[0].replanner
    follower = PurePursuitFollower(path, final_leg_m=replanner.final_leg_m)
    robot = Walker(path[0].copy(), yaw)
    walked = []
    for step in range(3000):
        true_xy, true_yaw = robot.xy[None], np.array([robot.yaw])
        xy, heading = sensing.follower_pose(
            true_xy, true_yaw, np.array([step == 0]), robot.velocity_world[None], np.array([robot.velocity[2]])
        )
        out = follower.compute(xy[0, 0], xy[0, 1], float(heading[0]))
        if out.done:
            return robot, follower, np.array(walked)
        robot.step((out.vx, out.vy, out.wz), 0.02)
        walked.append(robot.xy)
        mapping, matching = sensing.due_map(step), sensing.due_objects(step)
        hits = _range_hits(world, robot.xy)[None] if mapping or matching else None
        routes = sensing.observe(
            (step + 1) * 0.02,
            robot.xy[None],
            np.array([robot.yaw]),
            progress=np.array([follower.progress]),
            active=[True],
            map_hits=hits if mapping else None,
            height_scan=world.height_scan(robot.xy, robot.yaw)[None] if sensing.due_scan(step) else None,
            object_hits=hits if matching else None,
        )
        if 0 in routes:
            follower = PurePursuitFollower(routes[0], final_leg_m=replanner.final_leg_m)
    raise AssertionError("the robot did not reach the end of its route")


def test_without_sensing_the_followers_steer_by_the_truth():
    sensing, _ = _sensing(OnboardCfg())
    xy, yaw = np.array([[2.0, 5.0], [3.0, 4.0]]), np.array([0.1, -0.2])
    out_xy, out_yaw = _start(sensing, xy, yaw)
    assert out_xy is xy and out_yaw is yaw and not sensing.localizing
    assert all(r.map is None and r.localizer is None and r.replanner is None for r in sensing.robots)
    assert not any(sensing.due_map(k) or sensing.due_scan(k) for k in range(100))
    assert sensing.observe(0.0, xy, yaw, progress=np.zeros(2), active=[True, True]) == {}
    assert sensing.robot_summary(0) == {} and sensing.traversability(0) is None
    summary = sensing.summary()
    assert summary["replan"] is False and summary["localize"] is None and "replans_total" not in summary
    with pytest.raises(ValueError):
        OnboardCfg(localize="gps")


def test_the_estimate_restarts_at_the_truth_and_follows_the_odometry():
    perfect = OnboardCfg(localize="odometry", drift=OdometryDriftCfg().scaled(0.0))
    sensing, _ = _sensing(perfect)
    xy, yaw = np.array([[2.0, 5.0], [3.0, 4.0]]), np.array([0.0, np.pi / 2])
    v = np.array([[0.5, 0.0], [0.0, 0.5]])  # both walk forward at 0.5 m/s
    sensing.follower_pose(xy, yaw, np.array([True, True]), v, np.zeros(2))
    for _ in range(50):  # 1 s
        xy = xy + v * 0.02
        out_xy, out_yaw = sensing.follower_pose(xy, yaw, np.array([False, False]), v, np.zeros(2))
    assert np.allclose(out_xy, xy, atol=1e-9) and np.allclose(out_yaw, yaw)  # perfect odometry: exact
    assert [r.restarts for r in sensing.robots] == [1, 1]
    # robot 1 respawns 2 m away: its estimate starts there; robot 0 goes on
    xy2 = xy + np.array([[0.01, 0.0], [2.0, 0.0]])
    out_xy, _ = sensing.follower_pose(xy2, yaw, np.array([False, True]), v, np.zeros(2))
    assert np.allclose(out_xy[1], xy2[1]) and [r.restarts for r in sensing.robots] == [1, 2]
    errors = np.array(sensing.robots[0].errors)
    assert errors.shape == (52, 3) and np.isclose(errors[-1, 0], 52 * 0.02) and errors[:, 1].max() < 0.02

    drifting = OnboardCfg(localize="odometry", seed=3)
    sensing, _ = _sensing(drifting, n=3)
    xy, yaw = np.tile([2.0, 5.0], (3, 1)), np.zeros(3)
    v = np.tile([0.6, 0.0], (3, 1))
    sensing.follower_pose(xy, yaw, np.ones(3, dtype=bool), v, np.zeros(3))
    for _ in range(1000):  # 20 s, 12 m
        xy = xy + v * 0.02
        out_xy, _ = sensing.follower_pose(xy, yaw, np.zeros(3, dtype=bool), v, np.zeros(3))
    error = np.hypot(*(out_xy - xy).T)
    assert error.min() > 0.05 and len(set(error.round(6))) == 3  # every robot drifts, each its own way
    summary = sensing.robot_summary(0)["localization"]
    assert summary["mode"] == "odometry" and summary["matches"] == {} and summary["restarts"] == 1
    assert np.isclose(summary["error_final_m"], error[0], atol=1e-3)
    assert sensing.robot_summary(0, until_t=10.0)["localization"]["error_final_m"] < summary["error_final_m"]
    total = sensing.summary()
    assert np.isclose(total["localization_error_final_mean_m"], np.mean(error), atol=2e-3)


def test_hits_go_where_the_robot_thinks_they_are():
    box = (7.0, 8.0, 4.5, 5.5, 0.6)
    cfg = OnboardCfg(replan=True, localize="odometry", drift=OdometryDriftCfg().scaled(0.0))
    sensing, world = _sensing(cfg, n=2, boxes=[box])
    true_xy = np.array([[5.0, 5.0], [5.0, 5.0]])
    yaw = np.zeros(2)
    _start(sensing, true_xy, yaw)
    sensing.robots[1].localizer.reset((5.0, 6.0, 0.0))  # robot 1 believes it is 1 m further north than it is
    hits = world.lidar(np.array([5.0, 5.0, 0.6]))
    sensing.observe(0.02, true_xy, yaw, progress=np.zeros(2), active=[True, True], map_hits=np.stack([hits, hits]))
    found = [sensing.robots[i].map.robot_obstacles() for i in range(2)]
    grid = sensing.traversability(0).grid
    shift = round(1.0 / grid.resolution)
    assert found[0].sum() > 3 and np.array_equal(found[1][shift:], found[0][:-shift])
    ys = grid.cell_centers()[1]
    assert ys[np.nonzero(found[0])[0]].min() > 4.5 and ys[np.nonzero(found[1])[0]].min() > 5.5


def test_schedule_and_inactive_robots():
    sensing, world = _sensing(OnboardCfg(replan=True, localize="map", map_period_s=0.2, scan_period_s=0.4))
    assert sensing.map_every == 10 and sensing.scan_every == 20
    assert [k for k in range(41) if sensing.due_map(k)] == [0, 10, 20, 30, 40]
    assert [k for k in range(41) if sensing.due_scan(k)] == [0, 20, 40]
    odometry_only, _ = _sensing(OnboardCfg(localize="odometry"))
    assert not any(odometry_only.due_scan(k) or odometry_only.due_map(k) for k in range(41))  # needs no sensor data
    xy, yaw = np.array([[5.0, 5.0], [5.0, 5.0]]), np.zeros(2)
    _start(sensing, xy, yaw)
    hits = world.lidar(np.array([5.0, 5.0, 0.6]))
    scan = world.height_scan(np.array([5.0, 5.0]), 0.0)
    sensing.observe(
        0.02,
        xy,
        yaw,
        progress=np.zeros(2),
        active=[True, False],
        map_hits=np.stack([hits, hits]),
        height_scan=np.stack([scan, scan]),
    )
    assert sensing.robots[0].map.num_hits > 0 and sensing.robots[1].map.num_hits == 0
    assert sum(sensing.robots[0].matches.values()) == 1 and not sensing.robots[1].matches
    assert sensing.robots[0].matches["flat"] == 1  # flat ground: nothing to match
    summary = sensing.robot_summary(0)
    assert summary["replans"] == 0 and summary["map_cells_seen"] > 100 and summary["mapped_obstacle_cells"] == 0
    assert summary["localization"]["mode"] == "map" and summary["localization"]["matches"] == {"flat": 1}
    total = sensing.summary()
    assert total["replans_total"] == 0 and total["robots_replanned"] == 0 and total["matches"] == {"flat": 1}
    assert total["settings"]["map"]["obstacle_height_m"] == 0.2


def test_the_object_match_runs_with_the_drone_obstacle_cells_only():
    boxes = [(6.0, 6.6, 6.5, 7.1, 0.6), (7.5, 8.0, 2.5, 3.3, 0.7), (3.0, 3.8, 3.0, 3.5, 0.5)]
    sensing, world = _sensing(OnboardCfg(localize="map"), boxes=boxes, obstacles=True)
    assert sensing.matching_objects and all(r.localizer.obstacle_distance is not None for r in sensing.robots)
    assert [k for k in range(41) if sensing.due_objects(k)] == [0, 20, 40]  # with every height scan
    xy, yaw = np.array([[5.0, 5.0], [5.0, 5.0]]), np.zeros(2)
    _start(sensing, xy, yaw)
    hits = _range_hits(world, xy[0])
    scan = world.height_scan(xy[0], 0.0)
    sensing.observe(
        0.02,
        xy,
        yaw,
        progress=np.zeros(2),
        active=[True, False],
        height_scan=np.stack([scan, scan]),
        object_hits=np.stack([hits, hits]),
    )
    assert sensing.robots[0].matches == {"flat": 1} and sensing.robots[0].object_matches == {"applied": 1}
    assert not sensing.robots[1].object_matches  # it stopped walking
    loc = sensing.robot_summary(0)["localization"]
    assert loc["matches"] == {"flat": 1} and loc["object_matches"] == {"applied": 1}
    total = sensing.summary()
    assert total["object_matches"] == {"applied": 1} and total["settings"]["match_objects"] is True
    assert total["settings"]["localizer"]["objects"]["min_height_m"] == 0.2
    # no surface map, the object match switched off, odometry alone: no object match, and no word of it in the summary
    for cfg, obstacles in (
        (OnboardCfg(localize="map"), False),
        (OnboardCfg(localize="map", match_objects=False), True),
        (OnboardCfg(localize="odometry"), True),
    ):
        off, _ = _sensing(cfg, boxes=boxes, obstacles=obstacles)
        assert not off.matching_objects and not any(off.due_objects(k) for k in range(41))
        assert all(r.localizer.obstacle_distance is None for r in off.robots)
        _start(off, xy, yaw)
        off.observe(0.02, xy, yaw, progress=np.zeros(2), active=[True, True], object_hits=np.stack([hits, hits]))
        assert not off.robots[0].object_matches
        assert "object_matches" not in off.robot_summary(0)["localization"] and "object_matches" not in off.summary()


def test_the_map_matches_on_bumpy_ground():
    sensing, world = _sensing(OnboardCfg(localize="map"), n=1, terrain=bumps)
    xy, yaw = np.array([[6.0, 5.0]]), np.zeros(1)
    _start(sensing, xy, yaw)
    scan = world.height_scan(xy[0], 0.0)[None]
    sensing.observe(0.02, xy, yaw, progress=np.zeros(1), active=[True], height_scan=scan)
    assert sensing.robots[0].matches == {"applied": 1}


def test_a_robot_on_its_own_estimate_detours_around_a_box():
    grid = GridSpec(0.0, 0.0, 0.25, 80, 40)  # 20 m x 10 m of bumpy ground
    drone = World(bumps).drone_map(grid)
    tcfg = replace(ROBOT, max_slope_deg=40.0, max_step_m=0.3)
    plan = plan_path(compute_traversability(drone, grid, tcfg), (2.0, 5.0), (18.0, 5.0))
    assert plan.success
    box = _box_on_the_path(plan.path_xy, 9.0)  # not on the drone's map
    world = World(bumps, [box])
    sensing = OnboardSensing(
        OnboardCfg(replan=True, localize="map", seed=1),
        grid=grid,
        elevation=drone,
        traversability_cfg=tcfg,
        footprints=[],
        obstacles=None,
        route_xy=plan.path_xy,
        goal_xy=(18.0, 5.0),
        num_robots=1,
        step_dt=0.02,
    )
    robot, _, walked = _walk(sensing, world, plan.path_xy)
    summary = sensing.robot_summary(0)
    closest = _distance_to_box(walked, box).min()
    assert np.hypot(*(robot.xy - (18.0, 5.0))) < 1.0
    assert summary["replans"] >= 1 and closest > 0.3, (summary["replans"], closest)
    loc = summary["localization"]
    assert loc["error_max_m"] < 0.2 and loc["matches"].get("applied", 0) > 20, loc


def test_with_an_approach_a_new_route_ends_in_one_too():
    """A box the drone did not map stands on a route that ends in an approach to a person. The robot's new route ends
    in one too, and it stops there facing the person."""
    grid = GridSpec(0.0, 0.0, 0.25, 80, 48)  # 20 m x 12 m of flat ground
    corners = ((15.1, 5.7), (16.9, 5.7), (16.9, 6.3), (15.1, 6.3))
    person = Footprint(16.0, 6.0, math.hypot(0.9, 0.3), "person", polygon=corners)  # lying along x, on the back
    drone = World(flat).drone_map(grid)

    def plan_fn(tmap, start_xy):
        return plan_approach(tmap, start_xy, person)

    first = plan_fn(compute_traversability(drone, grid, ROBOT, [person]), (2.0, 6.0))
    assert first.approach is not None, first.message
    box = _box_on_the_path(first.path_xy, 7.0)
    world = World(flat, [box])
    sensing = OnboardSensing(
        OnboardCfg(replan=True),
        grid=grid,
        elevation=drone,
        traversability_cfg=ROBOT,
        footprints=[person],
        obstacles=None,
        route_xy=first.path_xy,
        goal_xy=(person.x, person.y),
        num_robots=1,
        step_dt=0.02,
        final_leg_m=first.approach.leg_m,
        plan_fn=plan_fn,
    )
    rp = sensing.robots[0].replanner
    assert rp.plan_fn is plan_fn and rp.final_leg_m == first.approach.leg_m
    heading = first.path_xy[5] - first.path_xy[0]
    robot, follower, walked = _walk(sensing, world, first.path_xy, math.atan2(heading[1], heading[0]))
    closest = _distance_to_box(walked, box).min()
    assert rp.replans >= 1 and rp.events[0].reason == "blocked" and closest > 0.3, (rp.events, closest)
    # the last route ends in an approach leg too, to a stop 1 m from the outline, and the robot stops at the line across
    # it facing the person's centre
    stop = rp.route_xy[-1]
    assert rp.final_leg_m >= FollowerCfg().lookahead_m and follower.stops_at_line
    assert abs(footprint_distance(person, stop[None])[0] - 1.0) < 1e-6
    along = float((robot.xy - stop) @ follower.leg_direction)
    assert -FollowerCfg().stop_tolerance_m - 0.01 < along <= 0.0, along
    to_person = math.atan2(person.y - robot.xy[1], person.x - robot.xy[0])
    assert abs(math.degrees((robot.yaw - to_person + math.pi) % (2 * math.pi) - math.pi)) < 3.0


def _walk_the_crate_corridor(match_objects: bool) -> tuple[dict, float]:
    """A robot walks 18 m on flat ground between crates the drone mapped, its odometry drifting twice as much as by
    default. Returns its summary and how far from the goal it stopped [m]."""
    grid = GridSpec(0.0, 0.0, 0.25, 80, 40)  # 20 m x 10 m
    crates = []
    for k, x in enumerate(np.arange(3.5, 17.0, 2.5)):
        for side in (-1.0, 1.0):
            y = 5.0 + side * (1.3 + 0.3 * (k % 2))  # 1.3-1.6 m to the side of the corridor's middle
            crates.append((x - 0.3, x + 0.3, y - 0.3, y + 0.3, 0.6 + 0.1 * (k % 3)))
    world = World(flat, crates)
    drone, obstacles = world.drone_map(grid), world.drone_obstacles(grid)
    goal = (19.0, 5.0)
    plan = plan_path(compute_traversability(drone, grid, ROBOT, obstacles=obstacles), (1.0, 5.0), goal)
    assert plan.success, plan.message
    drift = OdometryDriftCfg().scaled(2.0)
    sensing = OnboardSensing(
        OnboardCfg(replan=True, localize="map", match_objects=match_objects, drift=drift),
        grid=grid,
        elevation=drone,
        traversability_cfg=ROBOT,
        footprints=[],
        obstacles=obstacles,
        route_xy=plan.path_xy,
        goal_xy=goal,
        num_robots=1,
        step_dt=0.02,
    )
    robot, _, _ = _walk(sensing, world, plan.path_xy)
    return sensing.robot_summary(0), float(np.hypot(*(robot.xy - goal)))


def test_the_object_match_keeps_mapped_crates_off_the_route():
    alone, alone_stop = _walk_the_crate_corridor(match_objects=False)
    matched, matched_stop = _walk_the_crate_corridor(match_objects=True)
    # on the height scan alone (it says nothing on flat ground) the estimate drifts, the robot maps the crates where
    # it thinks they are, closer to the route than they stand, and plans again
    assert set(alone["localization"]["matches"]) == {"flat"} and alone["localization"]["error_max_m"] > 1.0
    assert alone["replans"] >= 1 and alone_stop > 1.0, (alone["replan_events"], alone_stop)
    # with the object match the crates stay where the drone mapped them: no new route, and it stops at the goal
    loc = matched["localization"]
    assert loc["object_matches"].get("applied", 0) > 50 and loc["error_max_m"] < 0.3, loc
    assert matched["replans"] == 0 and matched_stop < 0.5, (matched["replan_events"], matched_stop)
    assert matched["mapped_obstacle_cells"] < 0.5 * alone["mapped_obstacle_cells"]


def test_plot_sensing_writes_a_file(tmp_path):
    box = (7.0, 8.0, 4.5, 5.5, 0.6)
    sensing, world = _sensing(OnboardCfg(replan=True, localize="odometry"), n=1, boxes=[box])
    xy, yaw = np.array([[2.0, 5.0]]), np.zeros(1)
    _start(sensing, xy, yaw)
    hits = world.lidar(np.array([4.0, 5.0, 0.6]))[None]
    sensing.observe(0.02, xy, yaw, progress=np.zeros(1), active=[True], map_hits=hits)
    tmap = sensing.traversability(0)
    first = plan_path(tmap, (2.0, 5.0), (14.0, 5.0))
    walked = np.column_stack([np.linspace(2.0, 13.6, 60), 5.0 + 1.2 * np.sin(np.linspace(0.0, np.pi, 60))])
    found = sensing.robots[0].map.found_cells(sensing.open_cells)
    assert found.any()
    with_estimate = plot_sensing(
        tmap,
        first,
        tmp_path / "figs" / "sensing.png",
        walked_xy=walked,
        routes=[(3.1, first.path_xy)],
        found=found,
        estimated_xy=walked + 0.1,
        errors=np.column_stack([np.linspace(0.0, last, 60) for last in (20.0, 0.4, 0.05)]),
        title="Test",
        subtitle="synthetic",
    )
    assert with_estimate.stat().st_size > 50_000
    alone = plot_sensing(tmap, first, tmp_path / "alone.png", walked_xy=walked, theme="dark")
    assert alone.stat().st_size > 30_000
