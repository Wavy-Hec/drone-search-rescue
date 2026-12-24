"""Tours past several people: the visiting order against brute force, the stops and legs, and ``--tour``."""

from __future__ import annotations

import itertools
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _planning import grid_of, reference_costs
from drone_lab.mapping import GridSpec
from drone_lab.paths import Area
from drone_lab.teaming.inputs import Pin, pins_from_data
from drone_lab.teaming.planner import direction_costs
from drone_lab.teaming.plots import plot_tour
from drone_lab.teaming.polyline import polyline_length
from drone_lab.teaming.robots import ROBOTS
from drone_lab.teaming.tour import (
    HELD_KARP_MAX_GOALS,
    held_karp_order,
    nearest_neighbour_order,
    plan_tour,
    route_cost,
    two_opt,
)
from drone_lab.teaming.traversability import Footprint, TraversabilityCfg, compute_traversability

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = str(PROJECT / "scripts" / "rescue_finale.py")


def _cell(tmap, xy):
    iy, ix, _ = tmap.world_to_cell(*xy)
    return int(iy), int(ix)


def _tour_cells(tmap, start, tour):
    """The start's cell, then the cell of each goal's stop, by goal."""
    stops = {i: _cell(tmap, leg.goal_snapped_xy) for i, leg in zip(tour.order, tour.legs, strict=True)}
    return [_cell(tmap, start)] + [stops[i] for i in sorted(stops)]


def _cost_table(tmap, cells):
    """Reference costs between every two of ``cells``."""
    costs = reference_costs(tmap.cost, cells, tmap.grid.resolution, direction_costs(tmap))
    return np.array([[from_cell[c] for c in cells] for from_cell in costs])


def _brute_force(table):
    """The cheapest order of the nodes ``1 .. n`` of all, its cost, and whether no other order ties with it."""
    costs = sorted((route_cost(table, [0, *order]), order) for order in itertools.permutations(range(1, len(table))))
    return list(costs[0][1]), costs[0][0], len(costs) == 1 or costs[1][0] - costs[0][0] > 1e-9


def _nodes(tour):
    """The tour as nodes of a cost table."""
    return [0] + [i + 1 for i in tour.order]


def _map_with_boxes(rng, size_m=10.0, boxes=5):
    """Flat ground with a few boxes of 1 m x 1 m, 0.6 m high."""
    grid, x, _ = grid_of(size_m, size_m, 0.2)
    z = np.zeros_like(x)
    for _ in range(boxes):
        cx, cy = rng.integers(8, grid.nx - 8, 2)
        z[cy - 2 : cy + 3, cx - 2 : cx + 3] = 0.6
    return compute_traversability(z, grid, TraversabilityCfg(robot_radius_m=0.35))


def _walled_map(gap):
    """10 m x 10 m of flat ground with a wall at x = 4 .. 4.8 m, open north of y = 7 m if there is a gap."""
    grid, x, _ = grid_of(10.0, 10.0, 0.1)
    z = np.zeros_like(x)
    z[0 : 70 if gap else 100, 40:48] = 0.6
    return compute_traversability(z, grid, TraversabilityCfg(robot_radius_m=0.35))


def test_route_cost_adds_up_the_table():
    x = np.array([0.0, 1.0, -1.5, 3.0])
    assert route_cost(np.abs(x[:, None] - x), [0, 1, 3, 2]) == 1.0 + 2.0 + 4.5


def test_orders_on_a_line():
    x = np.array([0.0, 1.0, -1.5, 3.0])  # the start, then nodes 1, 2 and 3
    table = np.abs(x[:, None] - x)
    assert nearest_neighbour_order(table) == [1, 3, 2]  # 7.5 m
    assert held_karp_order(table) == [2, 1, 3]  # first the one behind the start: 6 m
    assert two_opt(table, [1, 3, 2]) == [1, 3, 2]  # no reversal helps
    assert two_opt(table, [3, 1, 2]) == [2, 1, 3]
    assert held_karp_order(np.zeros((1, 1))) == []
    assert held_karp_order(np.array([[0.0, 2.0], [2.0, 0.0]])) == [1]


@pytest.mark.parametrize("n", range(2, 8))
def test_held_karp_finds_the_cheapest_of_all_orders(n):
    rng = np.random.default_rng(n)
    for _ in range(8):
        table = rng.random((n + 1, n + 1))
        table = table + table.T
        best, _, unique = _brute_force(table)
        assert unique and held_karp_order(table) == best


def test_two_opt_improves_the_nearest_neighbour_order():
    rng = np.random.default_rng(5)
    improved = 0
    for trial in range(30):
        n = 5 + trial % 16
        points = rng.random((n + 1, 2)) * 20.0
        table = np.linalg.norm(points[:, None] - points, axis=2)
        plain = nearest_neighbour_order(table)
        here = 0
        for k, node in enumerate(plain):
            assert table[here, node] == table[here, plain[k:]].min()
            here = node
        order = two_opt(table, plain)
        assert sorted(plain) == sorted(order) == list(range(1, n + 1))
        cost, plain_cost = route_cost(table, [0, *order]), route_cost(table, [0, *plain])
        assert cost <= plain_cost + 1e-12
        improved += cost < plain_cost - 1e-9
        for i, j in itertools.combinations(range(n), 2):  # no reversal is left that helps
            candidate = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
            assert route_cost(table, [0, *candidate]) >= cost - 1e-9
        if n <= 7:
            assert cost >= _brute_force(table)[1] - 1e-12
    assert improved >= 10


def test_a_tour_on_random_maps_is_the_cheapest():
    unique_optima = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        tmap = _map_with_boxes(rng)
        n = 3 + seed
        start = np.array([0.7, 0.7])
        goals = rng.uniform(0.5, 9.5, (n, 2))
        tour = plan_tour(tmap, start, goals, max_goal_snap_m=3.0)
        assert tour.success and tour.method == "held_karp" and tour.unreachable == [], tour.message
        assert sorted(tour.order) == list(range(n)) and len(tour.legs) == n

        # each stop is the reachable cell nearest to its goal
        cells = _tour_cells(tmap, start, tour)
        reachable = np.isfinite(reference_costs(tmap.cost, cells[:1], tmap.grid.resolution)[0])
        for goal, stop in zip(goals, cells[1:], strict=True):
            to_goal = np.linalg.norm(np.argwhere(reachable) - _cell(tmap, goal), axis=1)
            assert reachable[stop] and abs(math.dist(stop, _cell(tmap, goal)) - to_goal.min()) < 1e-9

        table = _cost_table(tmap, cells)
        best, best_cost, unique = _brute_force(table)
        assert abs(tour.cost - best_cost) < 1e-6
        if unique:
            unique_optima += 1
            assert _nodes(tour)[1:] == best
        for leg, (a, b) in zip(tour.legs, itertools.pairwise(_nodes(tour)), strict=True):
            assert abs(leg.graph_cost - table[a, b]) < 1e-6
    assert unique_optima >= 3


def test_a_wall_changes_the_order():
    start = (1.0, 1.0)
    goals = np.array([[6.0, 1.0], [1.0, 8.0]])  # the first is nearer, but on the other side of the wall
    grid = GridSpec(0.0, 0.0, 0.1, 100, 100)
    assert plan_tour(compute_traversability(np.zeros(grid.shape), grid), start, goals).order == [0, 1]
    tour = plan_tour(_walled_map(gap=True), start, goals)
    assert tour.success and tour.order == [1, 0]
    assert tour.leg_lengths_m[0] < 7.5 and 9.0 < tour.leg_lengths_m[1] < 13.0
    assert tour.legs[1].path_xy[:, 1].max() > 7.3


def test_goals_out_of_reach_are_left_out_and_reported():
    tmap = _walled_map(gap=False)
    west_1, west_2, in_the_wall = (2.0, 8.0), (2.0, 3.0), (4.2, 5.0)
    east, off_the_map = (8.0, 5.0), (12.0, 2.0)
    goals = [west_1, east, off_the_map, west_2, in_the_wall]
    tour = plan_tour(tmap, (1.0, 1.0), goals)
    assert tour.success and tour.unreachable == [1, 2]
    assert tour.order == [3, 4, 0] and len(tour.legs) == 3
    assert "2 unreachable" in tour.message
    beside_the_wall = tour.legs[1]
    assert beside_the_wall.goal_snapped_xy[0] < 4.0 - 0.35 and 0.2 + 0.35 < beside_the_wall.goal_snap_m < 1.0
    d = tour.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["order"] == [3, 4, 0] and d["unreachable"] == [1, 2] and [leg["goal"] for leg in d["legs"]] == [3, 4, 0]
    assert d["legs"][0]["goal_xy"] == [2.0, 3.0] and d["method"] == "held_karp"
    assert plan_tour(tmap, (1.0, 1.0), goals, max_goal_snap_m=0.4).unreachable == [1, 2, 4]

    for start, targets, reason in (
        ((1.0, 1.0), [], "no goals"),
        ((1.0, 1.0), [east, off_the_map], "no goal is reachable"),
        ((-5.0, 1.0), goals, "outside the map"),
    ):
        none = plan_tour(tmap, start, targets)
        assert not none.success and none.order == [] and none.legs == [] and none.method == ""
        assert none.unreachable == list(range(len(targets))) and reason in none.message
        assert none.length_m == 0.0 and none.cost == 0.0 and none.to_dict()["legs"] == []


def test_the_legs_connect_and_add_up():
    grid, x, _ = grid_of(10.0, 10.0, 0.1)
    z = np.zeros_like(x)
    z[0:55, 40:48] = z[70:100, 40:48] = 0.6  # a wall with a gap
    goals = np.array([[8.0, 2.0], [2.0, 8.5], [8.0, 8.0]])
    people = [Footprint(gx, gy, 0.6, "person") for gx, gy in goals]
    tmap = compute_traversability(z, grid, TraversabilityCfg(robot_radius_m=0.35), footprints=people)
    start = np.array([1.0, 2.0])
    tour = plan_tour(tmap, start, goals)
    assert tour.success and sorted(tour.order) == [0, 1, 2] and len(tour.legs) == 3

    assert np.linalg.norm(tour.legs[0].path_xy[0] - start) < 0.1
    for before, after in itertools.pairwise(tour.legs):
        assert np.array_equal(before.path_xy[-1], after.path_xy[0])
    for i, leg in zip(tour.order, tour.legs, strict=True):
        path = leg.path_xy
        assert leg.success and np.allclose(leg.goal_xy, goals[i]) and np.allclose(path[-1], leg.goal_snapped_xy)
        assert np.isfinite(tmap.sample(tmap.cost, path)).all()
        assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() <= 0.1 + 1e-6
        to_person = np.linalg.norm(path[-1] - goals[i])
        assert 0.6 + 0.35 - 0.1 <= to_person <= 0.6 + 0.35 + 0.3 and abs(leg.goal_snap_m - to_person) < 1e-9

    lengths = [polyline_length(leg.path_xy) for leg in tour.legs]
    assert np.allclose(tour.leg_lengths_m, lengths) and abs(tour.length_m - sum(lengths)) < 1e-9
    assert abs(polyline_length(np.vstack([leg.path_xy for leg in tour.legs])) - tour.length_m) < 1e-9
    assert tour.leg_costs == [leg.graph_cost for leg in tour.legs] and abs(tour.cost - sum(tour.leg_costs)) < 1e-9
    d = tour.to_dict()
    assert abs(d["length_m"] - sum(lengths)) < 1e-3 and abs(d["cost"] - tour.cost) < 1e-3
    assert abs(sum(leg["length_m"] for leg in d["legs"]) - d["length_m"]) < 2e-3
    assert [leg["from_xy"] for leg in d["legs"][1:]] == [leg["stop_xy"] for leg in d["legs"][:-1]]

    coarse = plan_tour(tmap, start, goals, spacing=0.3)
    assert coarse.order == tour.order
    spacing = np.linalg.norm(np.diff(coarse.legs[0].path_xy, axis=0), axis=1)
    assert spacing.max() <= 0.3 + 1e-6 and spacing.mean() > 0.2


def test_many_goals_use_nearest_neighbour_and_2opt():
    assert HELD_KARP_MAX_GOALS == 12
    rng = np.random.default_rng(21)
    tmap = _map_with_boxes(rng, size_m=12.0, boxes=6)
    start = np.array([0.7, 0.7])
    goals = rng.uniform(0.5, 11.5, (13, 2))
    for n, method in ((13, "nearest_neighbour_2opt"), (12, "held_karp")):
        tour = plan_tour(tmap, start, goals[:n], max_goal_snap_m=3.0)
        assert tour.success and tour.method == method and sorted(tour.order) == list(range(n))
        table = _cost_table(tmap, _tour_cells(tmap, start, tour))
        assert abs(tour.cost - route_cost(table, _nodes(tour))) < 1e-6
        assert tour.cost <= route_cost(table, [0, *nearest_neighbour_order(table)]) + 1e-6


def test_the_cross_slope_counts_between_the_stops():
    grid, x, _ = grid_of(10.0, 10.0, 0.2)
    z = math.tan(math.radians(15.0)) * x
    start = (2.1, 2.1)
    goals = np.array([[2.1, 8.1], [8.1, 2.1], [8.1, 8.1]])
    costs = []
    for weight in (0.0, 6.0):
        cfg = TraversabilityCfg(max_slope_deg=22.0, inflation_buffer_m=0.0, w_cross_slope=weight)
        tmap = compute_traversability(z, grid, cfg)
        table = _cost_table(tmap, [_cell(tmap, start)] + [_cell(tmap, xy) for xy in goals])
        best, best_cost, _ = _brute_force(table)
        tour = plan_tour(tmap, start, goals)
        assert abs(tour.cost - best_cost) < 1e-6
        costs.append(tour.cost)
    along_x, along_y, _, _ = direction_costs(tmap)
    assert abs(along_y[25, 25] - 6.0 * (15.0 / 22.0) ** 2) < 1e-6 and along_x.max() < 1e-9
    assert _nodes(tour)[1:] == best and abs(tour.leg_costs[0] - table[0, best[0]]) < 1e-6
    assert costs[1] > costs[0] + 5.0


def test_plot_tour_writes_a_file(tmp_path):
    tmap = _walled_map(gap=True)
    goals = [(6.0, 1.0), (1.0, 8.0), (8.0, 8.0)]
    pins = [Pin(id=str(k), label="person", x=x, y=y) for k, (x, y) in enumerate(goals)]
    tour = plan_tour(tmap, (1.0, 1.0), goals)
    path = tmp_path / "figs" / "tour.png"
    assert plot_tour(tmap, tour, path, pins=pins, source="synthetic", robot="Test robot") == path
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 30_000
    assert plot_tour(tmap, tour, tmp_path / "dark.png", theme="dark").stat().st_size > 30_000
    none = plan_tour(_walled_map(gap=False), (1.0, 1.0), [(8.0, 5.0)])
    assert not none.success and plot_tour(tmap, none, tmp_path / "none.png").stat().st_size > 20_000


@pytest.fixture
def needs_isaaclab():
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")


def _run(command):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    return subprocess.run(command, capture_output=True, text=True, timeout=300, env=env, cwd=PROJECT)


def _output_tail(done):
    return done.stdout[-2000:] + done.stderr[-2000:]


def _plan_tour_with_script(out: Path, *options: str) -> tuple[str, dict]:
    """Run ``rescue_finale.py`` with a tour. Returns what it printed and its ``tour.json``."""
    done = _run([sys.executable, SCRIPT, "--out", str(out), *options])
    assert done.returncode == 0, _output_tail(done)
    return done.stdout, json.loads((out / "tour.json").read_text())


def _leg_commands(out: Path) -> list[list[str]]:
    """The commands of ``tour_legs.sh``, split into words."""
    lines = (out / "tour_legs.sh").read_text().splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    return [shlex.split(line) for line in lines[1:] if not line.startswith("#")]


def _option(words: list[str], flag: str, count: int = 1) -> list[str]:
    """The ``count`` words after ``flag`` in a command."""
    k = words.index(flag)
    return words[k + 1 : k + 1 + count]


def _plan_leg(words: list[str]) -> dict:
    """The ``plan.json`` of a command of ``tour_legs.sh``, planned without walking."""
    assert words[-1] == "$@"
    done = _run([sys.executable, *words[1:-1], "--plan_only"])
    assert done.returncode == 0, _output_tail(done)
    return json.loads((Path(_option(words, "--out")[0]) / "plan.json").read_text())


def _plan_leg_with_default_stop(words: list[str], out: Path) -> dict:
    """The same command without its ``--standoff 0``."""
    words = [*words]
    k = words.index("--standoff")
    del words[k : k + 2]
    words[words.index("--out") + 1] = str(out)
    return _plan_leg(words)


def _check_leg_plan(plan: dict, leg: dict) -> None:
    """The command of a leg plans the leg of the tour, without a final approach."""
    assert plan["goal_pin"]["id"] == leg["pin"]["id"]
    assert plan["plan"]["approach"] is None and plan["approach_cfg"] is None
    np.testing.assert_allclose(plan["path_xy"], leg["path_xy"], atol=1e-6)


def _check_tour_files(out: Path, tour: dict) -> None:
    """The three files of a tour from the landing pad: connected legs, right totals and one command per leg."""
    start, speed = [-23.0, -18.0], 0.7
    legs = tour["legs"]
    assert [leg["leg"] for leg in legs] == list(range(1, len(legs) + 1))
    assert tour["order"] == [leg["pin"]["id"] for leg in legs] and tour["start_xy"] == start
    here = start
    for leg in legs:
        path = np.array(leg["path_xy"])
        assert math.dist(leg["from_xy"], here) < 0.2 and len(path) == len(leg["path_z"])
        assert path[0].tolist() == leg["from_xy"] and path[-1].tolist() == leg["stop_xy"]
        assert abs(polyline_length(path) - leg["length_m"]) < 0.01
        to_person = math.dist(leg["stop_xy"], (leg["pin"]["x"], leg["pin"]["y"]))
        assert abs(to_person - leg["stop_to_person_m"]) < 0.01 and to_person <= 2.5  # --max_goal_snap
        assert abs(leg["walk_time_s"] - leg["length_m"] / speed) < 0.06
        here = leg["stop_xy"]
    assert abs(tour["length_m"] - sum(leg["length_m"] for leg in legs)) < 0.01
    assert abs(tour["cost"] - sum(leg["cost"] for leg in legs)) < 0.01
    assert tour["cruise_speed_mps"] == speed and abs(tour["walk_time_s"] - tour["length_m"] / speed) < 0.06
    assert (out / "tour.png").stat().st_size > 50_000
    assert not (out / "plan.json").exists() and not (out / "summary.json").exists()

    here = start
    for k, (words, leg) in enumerate(zip(_leg_commands(out), legs, strict=True), start=1):
        assert words[:2] == ["python", SCRIPT] and words[-1] == "$@"
        assert np.allclose([float(v) for v in _option(words, "--start", 2)], here, atol=1e-3)
        assert _option(words, "--goal_pin") == [leg["pin"]["id"]]
        assert _option(words, "--out") == [f"{out}_leg{k}"]
        assert _option(words, "--standoff") == ["0"]
        assert "--tour_footprints" in words and "--tour" not in words and "--plan_only" not in words
        here = leg["stop_xy"]


def test_script_tour_on_the_ground_truth(needs_isaaclab, tmp_path):
    """``--tour 3`` on site 0: the three people nearest to the landing pad that the robot can reach."""
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    truth = scenario_for(SarSiteCfg(seed=0)).ground_truth()
    people = [p for p in pins_from_data(truth["objects"]) if p.label == "person"]
    people.sort(key=lambda p: math.hypot(p.x + 23.0, p.y + 18.0))
    out = tmp_path / "tour"
    printed, tour = _plan_tour_with_script(out, "--tour", "3")
    assert tour["robot"] == "custom_rubble" and tour["map_mode"] == "ground_truth" and tour["sar_seed"] == 0
    assert tour["people"] == len(people) == 11 and tour["max_people"] == 3 and tour["method"] == "held_karp"
    assert set(tour["unreachable"]) < {p.id for p in people}
    nearest = [p.id for p in people if p.id not in tour["unreachable"]][:3]
    assert sorted(tour["order"]) == sorted(nearest) and len(tour["legs"]) == 3
    _check_tour_files(out, tour)
    commands = _leg_commands(out)
    assert all(len(words) == 13 for words in commands)  # no option of this run to hand on
    assert " leg  person" in printed and printed.count("\n   ") >= 3
    assert "tour.json and tour_legs.sh" in printed

    leg = tour["legs"][0]
    _check_leg_plan(_plan_leg(commands[0]), leg)
    other = _plan_leg_with_default_stop(commands[0], tmp_path / "default_stop")
    assert other["plan"]["approach"] is not None and other["approach_cfg"]["stand_off_m"] == 1.0
    assert math.dist(other["path_xy"][-1], leg["stop_xy"]) > 0.25

    _, named = _plan_tour_with_script(tmp_path / "named", "--tour", "3", "--standoff", "0")
    assert {**named, "created": None} == {**tour, "created": None}


@pytest.mark.parametrize(
    ("option", "value", "reason"),
    [("--goal_pin", "person_04", "--tour visits the person pins"), ("--standoff", "1", "drop --standoff")],
)
def test_script_tour_refuses_a_goal_or_a_stand_off(needs_isaaclab, tmp_path, option, value, reason):
    done = _run([sys.executable, SCRIPT, "--out", str(tmp_path / "out"), "--tour", option, value])
    assert done.returncode != 0 and reason in done.stderr
    assert not (tmp_path / "out" / "tour.json").exists()


def _mission_report(folder: Path) -> Path:
    """A ground-station report of a flat site.

    The robot can reach people 4, 9 and 7 (10 m east of the landing pad, 12 m further north, 12 m further east). Person
    5 is in the middle of 6 m x 6 m the drone did not map, and person 3 is not confirmed. A box of 2.25 m x 2.25 m
    without a pin stands between the pad and person 4.
    """
    grid = GridSpec.for_survey(Area(-20.0, 20.0, -20.0, 20.0), 0.25)
    xs, ys = grid.cell_centers()
    z = np.zeros(grid.shape, dtype=np.float32)
    z[np.ix_(np.abs(ys + 16.0) < 3.0, np.abs(xs + 5.0) < 3.0)] = np.nan
    surface = np.zeros(grid.shape, dtype=np.float32)
    surface[4:13, 4:13] = 1.0  # x and y from -19.125 to -16.875 m
    maps = folder / "maps"
    maps.mkdir(parents=True)
    np.save(maps / "elevation_mean.npy", z)
    np.save(maps / "surface_max.npy", surface)
    (maps / "grid.json").write_text(json.dumps({"elevation_grid": grid.to_dict(), "area": [-20, 20]}))
    objects = [
        {"id": 1, "class": "landing_pad", "x": -23.0, "y": -18.0, "confirmed": True},
        {"id": 7, "class": "person", "x": -1.0, "y": -6.0, "confirmed": True},
        {"id": 5, "class": "person", "x": -5.0, "y": -16.0, "confirmed": True},
        {"id": 4, "class": "person", "x": -13.0, "y": -18.0, "confirmed": True},
        {"id": 3, "class": "person", "x": -13.0, "y": 0.0, "confidence": 0.4, "confirmed": False},
        {"id": 9, "class": "person", "x": -13.0, "y": -6.0, "confirmed": True},
    ]
    frame = "world (local ENU: x east, y north, z up) [m]"
    (folder / "detections.json").write_text(json.dumps({"frame": frame, "objects": objects}))
    return folder


def test_script_tour_on_a_mission_report(needs_isaaclab, tmp_path):
    radius = ROBOTS["custom"].traversability.robot_radius_m
    report = _mission_report(tmp_path / "mission")
    out = tmp_path / "all"
    printed, tour = _plan_tour_with_script(out, "--report", str(report), "--tour")
    assert tour["map_mode"] == "drone_map" and tour["pins_source"].endswith("detections.json")
    assert tour["people"] == 4 and tour["max_people"] is None
    assert tour["order"] == ["4", "9", "7"] and tour["unreachable"] == ["5"] and tour["method"] == "held_karp"
    assert "no route to person 5" in printed and "3 of 4 people (1 not reachable)" in printed
    _check_tour_files(out, tour)
    assert 32.0 < tour["length_m"] < 39.0

    # a pin without a height has no pose, so everybody gets the 1.2 m circle of a lying person
    cells = tour["grid"]["nx"] * tour["grid"]["ny"]
    assert tour["grid"]["nx"] == 209 and tour["traversability"]["num_footprints"] == 4
    assert abs(tour["traversability"]["object_fraction"] - 4 * math.pi * 1.2**2 / (0.25**2 * cells)) < 5e-4
    for leg in tour["legs"]:
        assert 1.2 + radius - 0.2 <= leg["stop_to_person_m"] <= 1.2 + radius + 0.36

    # the first leg goes around the box
    assert tour["surface_obstacle_cells"] == 81 and "surface map: 81 cells" in printed
    from_box_centre = np.abs(np.array(tour["legs"][0]["path_xy"]) + 18.0)
    to_box = np.hypot(*np.maximum(from_box_centre - 1.125, 0.0).T)
    assert to_box.min() >= radius - math.sqrt(2.0) * 0.25 and from_box_centre[:, 1].max() > 1.125 + radius

    commands = _leg_commands(out)
    for leg, words in zip(tour["legs"], commands, strict=True):
        assert _option(words, "--report") == [str(report)]
        _check_leg_plan(_plan_leg(words), leg)
    other = _plan_leg_with_default_stop(commands[0], tmp_path / "default_stop")
    assert other["plan"]["approach"] is not None and abs(other["plan"]["goal_snap_m"] - 2.2) < 1e-6

    # of the three nearest pins one is out of reach, so the farther person 7 is the third
    out = tmp_path / "three"
    options = ("--no_surface_obstacles", "--max_slope", "20")
    _, three = _plan_tour_with_script(out, "--report", str(report), "--tour", "3", *options)
    assert three["order"] == ["4", "9", "7"] and three["max_people"] == 3 and three["unreachable"] == ["5"]
    assert three["surface_obstacle_cells"] == 0 and three["traversability_cfg"]["max_slope_deg"] == 20.0
    _check_tour_files(out, three)
    assert three["legs"][0]["length_m"] < tour["legs"][0]["length_m"] - 0.2  # straight through the box
    for words in _leg_commands(out):
        assert "--no_surface_obstacles" in words and _option(words, "--max_slope") == ["20.0"]
