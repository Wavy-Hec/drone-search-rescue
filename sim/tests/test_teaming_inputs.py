"""Pins, elevation maps, the flat border around the site, and the figures of a plan and a walk."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from drone_lab.mapping import GridSpec
from drone_lab.teaming.approach import plan_approach
from drone_lab.teaming.inputs import (
    DEFAULT_FOOTPRINT_RADII,
    FACE_MIN_HORIZONTAL,
    Pin,
    extend_with_apron,
    footprints_from_pins,
    ground_truth_elevation,
    load_elevation,
    load_pins,
    on_map,
    pins_from_data,
    select_goal_pin,
    survey_site_bounds,
)
from drone_lab.teaming.planner import plan_path
from drone_lab.teaming.plots import plot_plan, plot_walk, render_minimap
from drone_lab.teaming.traversability import Footprint, compute_traversability


def _write(path, data):
    path.write_text(json.dumps(data))
    return path


def test_load_pins_drone_gcs_and_plain_formats(tmp_path):
    person = {"id": 1, "class": "person", "x": 2.2, "y": -14.7, "z": 3.5, "confidence": 0.92, "confirmed": True}
    objects = [
        person,
        {"id": 2, "class": "car", "x": 7.5, "y": -14.8, "confirmed": True},
        {"id": 3, "class": "person", "x": 1.0, "y": 1.0, "confirmed": False},
        {"id": 4, "class": "Traffic Cone", "x": 3.0, "y": 4.0},
    ]
    gcs = _write(tmp_path / "detections.json", {"frame": "world (local ENU) [m]", "objects": objects})
    pins = load_pins(gcs)
    assert [p.id for p in pins] == ["1", "2", "4"]
    assert pins[0].label == "person" and abs(pins[0].confidence - 0.92) < 1e-12 and pins[0].z == 3.5
    assert pins[2].label == "traffic_cone" and (pins[2].x, pins[2].y) == (3.0, 4.0)
    assert len(load_pins(gcs, confirmed_only=False)) == 4
    (p,) = load_pins(_write(tmp_path / "pins.json", [{"class": "crate", "x": 1, "y": 2, "radius": 1.5}]))
    assert p.label == "crate" and p.radius == 1.5 and p.id == "0"
    wrapped = _write(tmp_path / "wrapped.json", {"pins": [{"class": "barrel", "x": 0, "y": 0}]})
    assert load_pins(wrapped)[0].label == "barrel"
    for bad in ({"nothing": 1}, {"pins": ["person"]}):
        with pytest.raises(ValueError, match="bad.json: no list of pins"):
            load_pins(_write(tmp_path / "bad.json", bad))


@pytest.mark.parametrize(
    "record", [{"class": "person", "x": 1.0}, {"x": 1.0, "y": 2.0}, {"cls": "person", "pos": [1.0, 2.0]}]
)
def test_a_pin_without_a_class_or_a_place_is_refused(record):
    pins = [{"class": "person", "x": 0.0, "y": 0.0}, record]
    with pytest.raises(ValueError, match="mine.json: pin 1 "):
        pins_from_data(pins, source="mine.json")


def test_ground_truth_records_become_pins_with_exact_footprints():
    records = [
        {
            "id": 9,
            "name": "person_03",
            "class": "person",
            "category": "person",
            "pose": "lying_face_down",
            "x": -5.09,
            "y": -10.97,
            "z": 0.22,
            "position": [-4.2, -11.0, 0.0],  # the feet
            "footprint_xy": [[-6.0, -11.3], [-4.2, -11.3], [-4.2, -10.6], [-6.0, -10.6]],
        },
        {
            "id": 30,
            "name": "tree_01",
            "class": None,
            "category": "tree",
            "x": 3.0,
            "y": 4.0,
            "footprint_xy": [[2.5, 3.5], [3.5, 3.5], [3.5, 4.5], [2.5, 4.5]],
        },
        {"id": 0, "name": "landing_pad_00", "class": "landing_pad", "category": "landing_pad", "x": -23, "y": -18},
    ]
    pins = pins_from_data(records)
    assert [p.id for p in pins] == ["person_03", "tree_01", "landing_pad_00"]
    person, tree, pad = pins
    assert (person.x, person.y, person.pose) == (-5.09, -10.97, "lying_face_down")  # the centre, not the feet
    assert tree.label == "tree" and len(person.polygon) == 4
    fps = footprints_from_pins(pins)
    assert [f.label for f in fps] == ["person", "tree"]  # the pad is walkable
    assert fps[0].polygon == person.polygon and abs(fps[0].radius - np.hypot(0.91, 0.37)) < 0.01


def test_ground_truth_people_get_the_direction_their_face_looks():
    from drone_lab.sar.assets import assets_of
    from drone_lab.sar.people import POSES, pose_geometry

    asset = assets_of("person")[0].key
    face = np.asarray(pose_geometry(asset, "sitting").face[:2])
    face /= np.linalg.norm(face)

    def record(name, pose, yaw_deg, category="person"):
        kind = {"class": category, "category": category, "asset": asset}
        return {"id": 1, "name": name, **kind, "pose": pose, "yaw_deg": yaw_deg, "x": 1.0, "y": 2.0}

    pins = pins_from_data(
        [
            record("person_02", "sitting", 90.0),
            record("person_03", "lying_back", 10.0),
            record("person_04", "standing", 30.0),  # a T-pose character, which faces -y before its yaw
            record("person_05", "lying_face_up", 30.0),
            record("crate_00", "upright", 0.0, category="crate"),
            {"id": 31, "class": "person", "x": 2.2, "y": -14.7, "confirmed": True},  # a drone pin
        ]
    )
    sitting, back, tpose, tpose_lying, crate, pin = pins
    assert np.allclose(sitting.face_xy, [-face[1], face[0]]) and abs(np.hypot(*sitting.face_xy) - 1.0) < 1e-12
    assert np.allclose(tpose.face_xy, [np.sin(np.radians(30.0)), -np.cos(np.radians(30.0))])
    assert back.face_xy is None and tpose_lying.face_xy is None and crate.face_xy is None and pin.face_xy is None
    # kept through the pin's own record
    (again,) = pins_from_data([sitting.to_dict()])
    assert np.allclose(again.face_xy, sitting.face_xy, atol=1e-4) and "face_xy" not in pin.to_dict()
    # the threshold parts the poses: lying on the back looks up, every other pose along the ground
    for spec in assets_of("person"):
        for pose in POSES:
            f = pose_geometry(spec.key, pose).face
            assert (np.hypot(f[0], f[1]) < FACE_MIN_HORIZONTAL) == pose.startswith("lying_back"), (spec.key, pose)


def test_the_face_looks_where_the_site_turned_each_responder():
    """The site turns every responder towards the vehicle or the centre of the area, up to 0.4 rad off."""
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    from drone_lab.sar.natural_people import RESPONDER_GROUP
    from drone_lab.sar.people import pose_geometry
    from drone_lab.sar.scenario import ScenarioCfg, TerrainSite, generate_scenario

    gt = generate_scenario(ScenarioCfg(seed=0), site=TerrainSite()).ground_truth()
    a = gt["area"]
    targets = [np.array([0.5 * (a["x_min"] + a["x_max"]), 0.5 * (a["y_min"] + a["y_max"])])]
    targets += [np.array([o["x"], o["y"]]) for o in gt["objects"] if o["category"] == "vehicle"]
    pins = {p.id: p for p in pins_from_data(gt["objects"])}
    responders = [o for o in gt["objects"] if o.get("group") == RESPONDER_GROUP]
    assert responders
    for o in responders:
        f = pins[o["name"]].face_xy
        head = pose_geometry(o["asset"], o["pose"]).face
        turn = np.arctan2(head[0], -head[1])  # the pose's face away from -y, in its asset frame
        off = [np.arctan2(f[1], f[0]) - np.arctan2(*(t - o["center"][:2])[::-1]) - turn for t in targets]
        assert min(abs((d + np.pi) % (2 * np.pi) - np.pi) for d in off) <= 0.4 + 1e-3, o["name"]


def test_footprints_and_goal_selection():
    pins = [
        Pin("a", "person", 5.0, 5.0),
        Pin("b", "person", -3.0, 0.0),
        Pin("c", "landing_pad", 0.0, 0.0),
        Pin("d", "vehicle", 8.0, 1.0),
        Pin("e", "mystery", 1.0, 1.0),
        Pin("f", "crate", 2.0, 2.0, radius=0.3),
    ]
    fps = footprints_from_pins(pins, radii={"vehicle": 3.0})
    by_label = {f.label: f.radius for f in fps}
    assert "landing_pad" not in by_label  # walkable
    assert by_label["vehicle"] == 3.0 and by_label["person"] == DEFAULT_FOOTPRINT_RADII["person"]
    assert by_label["mystery"] == 0.5 and by_label["crate"] == 0.3
    assert select_goal_pin(pins, pin_id="a").id == "a"
    assert select_goal_pin(pins, pin_id="zz") is None


def test_load_elevation_from_drone_lab_and_drone_gcs_runs(tmp_path):
    grid = GridSpec(-20.125, -20.125, 0.25, 161, 161)
    z = np.random.default_rng(0).normal(size=grid.shape).astype(np.float32)
    np.save(tmp_path / "elevation_map.npy", z)
    meta = _write(tmp_path / "map_meta.json", {"source": "isaac_sim", "grid": grid.to_dict()})
    z2, g2, desc = load_elevation(tmp_path)
    assert g2 == grid and np.allclose(z2, z) and "elevation_map.npy" in desc

    maps = tmp_path / "gcs" / "maps"
    maps.mkdir(parents=True)
    np.save(maps / "elevation_max.npy", z)
    _write(maps / "grid.json", {"elevation_grid": grid.to_dict(), "note": "..."})
    z3, g3, _ = load_elevation(tmp_path / "gcs", layer="max")
    assert g3 == grid and np.allclose(z3, z)

    bare = tmp_path / "bare.npy"
    np.save(bare, z[:10, :12])
    grid_json = _write(tmp_path / "g.json", {"x_min": 0, "y_min": 0, "resolution": 0.5, "nx": 12, "ny": 10})
    z4, g4, _ = load_elevation(bare, grid_json)
    assert g4.shape == (10, 12) and z4.shape == (10, 12)
    with pytest.raises(ValueError):
        load_elevation(bare, meta)


TERRAIN, SITE = (-20.0, 20.0, -20.0, 20.0), (-26.0, 26.0, -26.0, 26.0)


def _nearest(centres, value) -> int:
    return int(np.argmin(np.abs(centres - value)))


def test_extend_with_apron_keeps_the_drone_cells_and_the_lattice():
    grid = GridSpec(-20.125, -20.125, 0.25, 161, 161)  # GridSpec.for_survey of the 40 m area
    z = np.random.default_rng(1).normal(size=grid.shape)
    z[40:60, 70:90] = np.nan  # a patch the drone did not see
    assert not on_map(grid, (-23.0, -18.0)) and on_map(grid, (-20.0, -18.0))
    z2, g2, apron = extend_with_apron(z, grid, TERRAIN, SITE)
    assert g2 == GridSpec(-26.125, -26.125, 0.25, 209, 209)  # the same cell edges, now covering the whole site
    assert on_map(g2, (-23.0, -18.0)) and z2.shape == g2.shape == apron.shape
    inner = z2[24:185, 24:185]
    assert np.array_equal(inner, z, equal_nan=True) and not apron[24:185, 24:185].any()
    assert np.all(z2[apron] == 0.0)
    # the apron ring is 6 m wide minus the drone's own 0.125 m strip; the outermost cells straddle the site edge
    # (half of them would be beyond the terrain mesh) and stay unknown
    xs, ys = g2.cell_centers()
    assert np.isnan(z2[0, :]).all() and np.isnan(z2[:, -1]).all()
    ix, iy = _nearest(xs, -23.0), _nearest(ys, -18.0)
    assert apron[iy, ix] and z2[iy, ix] == 0.0
    assert apron.sum() == 207 * 207 - 161 * 161
    # a map of only part of the terrain: the unmapped terrain between it and the apron stays unknown
    small = GridSpec(-16.125, -16.125, 0.25, 129, 129)
    z3, g3, apron3 = extend_with_apron(np.zeros(small.shape), small, TERRAIN, SITE, height=0.5)
    assert g3 == g2 and np.all(z3[apron3] == 0.5)
    ix = _nearest(xs, -18.0)  # x = -18: terrain, outside the small map
    assert np.isnan(z3[100, ix]) and not apron3[100, ix]
    # cells across the terrain edge (x = -20 inside the cell) are neither apron nor made up
    ix = _nearest(xs, -20.0)
    assert xs[ix] - 0.125 < -20.0 < xs[ix] + 0.125 and np.isnan(z3[100, ix])
    # a map that already covers the site is returned unchanged
    z4, g4, apron4 = extend_with_apron(z2, g2, TERRAIN, SITE)
    assert g4 == g2 and np.array_equal(z4, z2, equal_nan=True) and not apron4.any()
    with pytest.raises(ValueError):
        extend_with_apron(z[:10], grid, TERRAIN, SITE)


def test_apron_fills_the_unmapped_border_of_a_site_sized_map():
    """A ground-station map spans the whole site but knows only what the drone scanned."""
    grid = GridSpec(-26.125, -26.125, 0.25, 209, 209)
    xs, ys = grid.cell_centers()
    z = np.full(grid.shape, np.nan)
    z[ys < -10.0, :] = 0.05  # the drone scanned the southern strip only, border included
    z2, g2, apron = extend_with_apron(z, grid, TERRAIN, SITE)
    assert g2 == grid and apron.any()
    assert np.array_equal(z2[~apron], z[~apron], equal_nan=True)
    assert np.isnan(z[apron]).all() and np.all(z2[apron] == 0.0)
    iy0, iy_south = _nearest(ys, 0.0), _nearest(ys, -23.0)
    ix_west, ix0 = _nearest(xs, -23.0), _nearest(xs, 0.0)
    assert apron[iy0, ix_west] and np.isnan(z2[iy0, ix0])  # unscanned border filled, unscanned terrain not
    assert z2[iy_south, ix_west] == 0.05 and not apron[iy_south, ix_west]  # the drone's own border cells kept


def test_a_start_on_the_apron_plans_from_the_landing_pad():
    grid = GridSpec(-20.125, -20.125, 0.25, 161, 161)
    xs, ys = grid.cell_centers()
    z = 0.3 * np.sin(xs[None, :] / 3.0) * np.cos(ys[:, None] / 4.0)  # gentle hills (< 8 deg)
    z[np.ix_((ys > -14) & (ys < -10), (xs > -18) & (xs < -2))] += 1.0  # a 1 m high block: no-go
    pad, person = (-23.0, -18.0), (-4.5, -6.0)
    fps = [Footprint(*person, 1.0, "person")]
    plan = plan_path(compute_traversability(z, grid, footprints=fps), pad, person)
    assert not plan.success and plan.failure == "start_outside" and plan.start_failed
    z2, g2, apron = extend_with_apron(z, grid, TERRAIN, SITE)
    t = compute_traversability(z2, g2, footprints=fps)
    plan = plan_path(t, pad, person)
    assert plan.success, plan.message
    assert plan.start_snap_m < 0.2 and np.linalg.norm(plan.path_xy[0] - pad) < 0.2
    # from the apron onto the drone's map and around the block, never on a no-go cell; stops next to the person
    assert np.all(np.isfinite(t.sample(t.cost, plan.path_xy))) and apron[t.world_to_cell(*plan.path_xy[0])[:2]]
    assert 1.0 <= plan.goal_snap_m <= 2.5


def test_ground_truth_elevation_matches_the_survey_terrain():
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    z, grid, desc = ground_truth_elevation(0.5)
    assert grid.shape == (104, 104) and (grid.x_min, grid.y_min) == (-26.0, -26.0)
    assert np.isfinite(z).all() and -1.6 < z.min() < -1.2 and 3.0 < z.max() < 3.6
    assert abs(float(z[2, 2])) < 1e-9  # the flat border


def test_survey_site_bounds():
    pytest.importorskip("isaaclab")
    from drone_lab.terrain import SURVEY_TERRAIN_CFG

    assert survey_site_bounds() == (TERRAIN, SITE)
    wider = SURVEY_TERRAIN_CFG.replace(border_width=8.0)  # the video passes the terrain of its scene
    assert survey_site_bounds(wider) == (TERRAIN, (-28.0, 28.0, -28.0, 28.0))


def _plan_past_a_wall():
    g = GridSpec(0.0, 0.0, 0.2, 60, 60)
    z = np.zeros(g.shape)
    z[10:40, 25:30] = 1.0
    z[45:55, 5:15] = np.nan
    person = Pin("goal", "person", 10.0, 3.0)
    footprints = [Footprint(10.0, 3.0, 0.6, "person"), Footprint(3.0, 9.0, 0.8, "crate")]
    t = compute_traversability(z, g, footprints=footprints)
    plan = plan_path(t, (1.5, 3.0), (10.0, 3.0))
    assert plan.success
    return t, plan, person


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_plan_figure(tmp_path, theme):
    t, plan, person = _plan_past_a_wall()
    pins = [person, Pin("2", "crate", 3, 9)]
    png = plot_plan(t, plan, tmp_path / "plan.png", pins=pins, goal_pin=person, source="synthetic", theme=theme)
    assert png.stat().st_size > 20_000


def test_walk_figure_and_minimap(tmp_path):
    t, plan, person = _plan_past_a_wall()
    xy = plan.path_xy[::4][:50]
    n = len(xy)
    walk = {
        "t": np.linspace(0, 20, 50)[:n],
        "x": xy[:, 0],
        "y": xy[:, 1],
        "speed": np.full(n, 0.6),
        "cmd_vx": np.full(n, 0.7),
        "dist_goal": np.linspace(9, 0.2, 50)[:n],
        "falls": [(7.0, 4.0, 3.0)],
    }
    summary = {
        "success": True,
        "time_s": 20.0,
        "walked_length_m": 9.0,
        "planned_length_m": 9.2,
        "falls": 1,
        "final_distance_to_person_m": 1.1,
        "physics": "newton_mjwarp",
    }
    png = plot_walk(t, plan, walk, tmp_path / "walk.png", pins=[person], goal_pin=person, summary=summary)
    assert png.stat().st_size > 20_000
    img, to_px = render_minimap(t, plan, pins=[person], goal_pin=person, size_px=200)
    assert img.shape == (200, 200, 3) and img.dtype == np.uint8
    c, r = to_px(np.array([plan.path_xy[0, 0]]), np.array([plan.path_xy[0, 1]]))
    assert 0 <= c[0] < 200 and 0 <= r[0] < 200


def test_plan_figure_and_minimap_show_the_approach(tmp_path):
    g = GridSpec(0.0, 0.0, 0.2, 80, 60)
    outline = ((11.65, 5.7), (12.35, 5.7), (12.35, 6.3), (11.65, 6.3))
    person = Pin("person_01", "person", 12.0, 6.0, pose="sitting", polygon=outline, face_xy=(-1.0, 0.0))
    fp = Footprint(12.0, 6.0, 0.46, "person", polygon=outline)
    t = compute_traversability(np.zeros(g.shape), g, footprints=[fp])
    plan = plan_approach(t, (2.0, 3.0), fp, face_xy=person.face_xy)
    assert plan.approach is not None
    for theme in ("light", "dark"):
        png = plot_plan(t, plan, tmp_path / f"plan_{theme}.png", pins=[person], goal_pin=person, theme=theme)
        assert png.stat().st_size > 20_000
    # the leg, the stop and the heading are drawn on the minimap; without an approach it is the plain route's
    drawn, _ = render_minimap(t, plan, pins=[person], goal_pin=person, size_px=200)
    plain, _ = render_minimap(t, replace(plan, approach=None), pins=[person], goal_pin=person, size_px=200)
    assert drawn.shape == plain.shape and np.any(drawn != plain)
