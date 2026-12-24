"""The generated site with T-pose people, whose layout the natural people start from (needs Isaac Lab, no simulator)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from _sar_site import check_inside_area, check_spacing, sar_scenario, terrain_site
from drone_lab.paths import Area, lawnmower
from drone_lab.sar.assets import ASSETS, CLASS_IDS, CLASSES, GROUND_MATERIALS, UNLABELED
from drone_lab.sar.camera import quat_xyzw_to_matrix
from drone_lab.sar.placement import _CLEARANCE, BUILDING_TILES, Placer, _person_parts
from drone_lab.sar.scenario import GROUND_TRUTH_FORMAT, ScenarioCfg, generate_scenario

SEEDS = (0, 1, 2)


def _tpose(seed: int):
    return sar_scenario(seed, "tpose")


def _footprint_samples(obj) -> np.ndarray:
    """Points 5 cm apart in an object's footprint."""
    corners = np.asarray(obj.footprint_xy, dtype=float)
    along, across = corners[1] - corners[0], corners[3] - corners[0]
    u = np.linspace(0, 1, max(2, int(np.linalg.norm(along) / 0.05)))
    v = np.linspace(0, 1, max(2, int(np.linalg.norm(across) / 0.05)))
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return corners[0] + uu.reshape(-1, 1) * along + vv.reshape(-1, 1) * across


def test_generator_is_deterministic():
    def objects_and_all(seed: int) -> tuple[str, str]:
        truth = generate_scenario(ScenarioCfg(seed=seed), site=terrain_site()).ground_truth()
        return json.dumps(truth["objects"]), json.dumps(truth, sort_keys=True)

    first = objects_and_all(7)
    assert objects_and_all(7) == first
    assert objects_and_all(8)[0] != first[0]
    np.random.seed(123)
    state = np.random.get_state()[1].copy()
    assert objects_and_all(7) == first
    assert np.array_equal(state, np.random.get_state()[1]), "used numpy's global random numbers"


def test_class_list():
    assert CLASSES == ("person", "vehicle", "crate", "barrel", "pallet", "cone", "landing_pad")
    assert [CLASS_IDS[c] for c in CLASSES] == list(range(7))
    assert {a.category for a in ASSETS.values()} == set(CLASSES) - {"landing_pad"} | {UNLABELED}


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_counts_and_labels(seed):
    sc = _tpose(seed)
    n = sc.counts()
    assert 6 <= n["person"] <= 10, n
    assert n["vehicle"] == 1 and n["landing_pad"] == 1, n
    assert n["crate"] >= 5 and n["barrel"] >= 3 and n["pallet"] >= 3 and n["cone"] >= 5, n
    assert 3 <= n[UNLABELED] <= 6, n
    people = sc.by_category("person")
    assert any(p.pose.startswith("lying") for p in people) and any(p.pose == "standing" for p in people)
    assert sum(p.near_block for p in people) >= 2, "too few people next to a collapsed building"
    assert all(p.near_step for p in people if p.near_block)
    for o in sc.objects:
        assert o.labeled == (o.category != UNLABELED), o.name
        assert o.category in CLASSES or o.category == UNLABELED
    assert len({o.name for o in sc.objects}) == len(sc.objects)


@pytest.mark.parametrize("seed", SEEDS)
def test_objects_rest_on_the_terrain_and_not_inside_blocks(seed):
    """No terrain reaches into an object, and the ground under it is flat within the tolerance."""
    site = terrain_site()
    for o in _tpose(seed).objects:
        bottom = o.aabb_min[2]
        if o.category == UNLABELED:
            trunk = site.heights(np.array(o.position[:2]) + np.array([[0, 0], [0.3, 0], [0, 0.3]]))
            assert abs(o.position[2] - np.median(trunk)) < 0.35, o.name
        elif o.category == "person":
            spec = ASSETS[o.asset]
            body_lo, body_hi, arms_lo, arms_hi = _person_parts(spec.bbox_min, spec.bbox_max)
            placed = (o.pose, o.yaw, o.scale, o.position[:2])
            body = site.heights(Placer.posed_box_points(body_lo, body_hi, *placed))
            arms = site.heights(Placer.posed_box_points(arms_lo, arms_hi, *placed))
            assert np.all(np.isfinite(body)) and np.all(np.isfinite(arms)), o.name
            assert body.max() <= bottom + 0.02 and body.min() >= bottom - 0.16, (o.name, body.min(), body.max(), bottom)
            if o.pose == "standing":
                assert arms.max() <= bottom + 1.0, (o.name, "terrain reaches the arms")
            else:
                assert arms.max() <= bottom + 0.02 and arms.min() >= bottom - 0.16, (o.name, "arms not on the ground")
        else:
            z = site.heights(_footprint_samples(o))
            assert np.all(np.isfinite(z)), o.name
            assert z.max() <= bottom + 0.02 and z.min() >= bottom - 0.16, (o.name, z.min(), z.max(), bottom)
            assert abs(o.ground_z - bottom) < 1e-6, o.name


@pytest.mark.parametrize("seed", SEEDS)
def test_spacing_and_area(seed):
    sc = _tpose(seed)
    check_spacing(sc)
    for o in sc.labeled():
        if o.category != "landing_pad" and o.group != "pad_cones":
            check_inside_area(sc, o)
            assert o.in_area


@pytest.mark.parametrize("seed", SEEDS)
def test_people_poses_and_trees_below_survey_altitude(seed):
    sc = _tpose(seed)
    for p in sc.by_category("person"):
        height = p.aabb_max[2] - p.aabb_min[2]
        assert abs(np.linalg.norm(p.quat_xyzw) - 1) < 1e-9
        up = quat_xyzw_to_matrix(p.quat_xyzw)[:, 2]
        if p.pose.startswith("lying"):
            assert height < 0.5 and max(p.half_extents[:2]) * 2 > 1.5, (p.name, height)
            assert abs(up[2]) < 1e-6, p.name
        else:
            assert 1.5 < height < 1.95, (p.name, height)
            assert abs(up[2] - 1) < 1e-6, p.name
    for t in sc.by_category(UNLABELED):
        assert t.aabb_max[2] <= sc.flight_z - sc.cfg.tree_top_margin + 1e-6, (t.name, t.aabb_max[2])


@pytest.mark.parametrize("seed", SEEDS)
def test_near_step_and_near_block_on_a_finer_grid(seed):
    """The generator looks at a 25 cm grid. Measured here every 5 cm, a bit further out (loose) and closer (strict)."""
    site = terrain_site()

    def tiles_of_steps(p, grow: float, rise: float) -> list[str]:
        """Tiles of the points at least ``rise`` above the person, up to about 1.3 m + ``grow`` from the footprint."""
        reach = _CLEARANCE["person_lying" if p.pose.startswith("lying") else "person_standing"] + 1.3 + grow
        hx, hy = p.half_extents[0] + reach, p.half_extents[1] + reach
        u, w = np.meshgrid(np.arange(-hx, hx + 1e-9, 0.05), np.arange(-hy, hy + 1e-9, 0.05), indexing="ij")
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        xy = np.column_stack([u.ravel() * c - w.ravel() * s, u.ravel() * s + w.ravel() * c]) + np.asarray(p.center[:2])
        high = site.heights(xy) >= p.ground_z + rise
        return [site.tile_of(float(x), float(y)) for x, y in xy[high]]

    for p in _tpose(seed).by_category("person"):
        loose, strict = tiles_of_steps(p, 0.3, 0.5), tiles_of_steps(p, -0.5, 0.7)
        assert loose or not p.near_step, p.name
        assert p.near_step or not strict, p.name
        assert any(t in BUILDING_TILES for t in loose) or not p.near_block, p.name
        assert p.near_block or not any(t in BUILDING_TILES for t in strict), p.name


def test_a_terrace_or_a_crater_is_a_step_but_no_building():
    people = _tpose(0).by_category("person")
    # person_01 stands by a pyramid terrace, person_05 below a hill, person_08 in the crater
    assert {p.name for p in people if p.near_step and not p.near_block} == {"person_01", "person_05", "person_08"}
    assert sum(p.near_block for p in people) == 6


def test_seed0_layout_is_stable():
    """Seed 0 is the demo site. Its people are named in scripts and documented runs (``--goal_pin person_08``)."""
    expected = {
        "landing_pad_00": ("upright", (-23.00, -18.00, 0.00)),
        "vehicle_00": ("upright", (-8.46, -13.16, 0.01)),
        "person_00": ("standing", (17.75, -13.35, 1.42)),
        "person_01": ("standing", (10.70, 18.73, 0.18)),
        "person_02": ("lying_face_up", (-10.52, -17.35, 0.00)),
        "person_03": ("lying_face_down", (-5.09, -10.97, 0.00)),
        "person_04": ("lying_face_up", (-11.99, -10.42, 0.00)),
        "person_05": ("standing", (-17.61, -0.42, -0.01)),
        "person_06": ("lying_face_up", (-9.35, 11.56, 0.09)),
        "person_07": ("lying_face_down", (-4.05, -14.90, 0.00)),
        "person_08": ("lying_face_down", (-14.77, -4.85, -1.31)),
    }
    sc = _tpose(0)
    got = {o.name: o for o in sc.objects if o.category in ("person", "vehicle", "landing_pad")}
    assert set(got) == set(expected), sorted(got)
    for name, (pose, place) in expected.items():
        o = got[name]
        assert o.pose == pose, (name, o.pose)
        assert np.allclose([o.center[0], o.center[1], o.ground_z], place, atol=0.011), (name, o.center)
    assert len(sc.objects) == 43 and sc.counts()["crate"] == 9 and sc.counts()["tree"] == 4, sc.counts()


def test_landing_pad_and_home():
    sc = _tpose(0)
    (pad,) = sc.by_category("landing_pad")
    assert pad.ground_spread < 0.01 and not pad.in_area
    assert np.allclose(sc.home[:2], pad.center[:2])
    start = lawnmower(Area(*sc.area), sc.cfg.survey_spacing, sc.flight_z)[0]
    assert math.dist(start[:2], sc.home[:2]) <= 4.0, (start, sc.home)
    cones = [o for o in sc.objects if o.group == "pad_cones"]
    assert len(cones) == 4 and all(o.category == "cone" for o in cones)


def test_ground_truth_json():
    sc = _tpose(0)
    gt = json.loads(json.dumps(sc.ground_truth()))
    assert gt["format"] == GROUND_TRUTH_FORMAT and gt["classes"] == list(CLASSES)
    assert gt["home"]["landing_pad"] == "landing_pad_00"
    assert sum(gt["counts"].values()) == len(gt["objects"]) == len(sc.objects)
    for rec, o in zip(gt["objects"], sc.objects, strict=True):
        assert rec["prim_path"] == f"/World/sar/objects/{o.name}"
        assert (rec["x"], rec["y"], rec["z"]) == tuple(round(v, 3) for v in o.center)
        assert rec["class"] == (o.category if o.labeled else None)
        assert rec["url"] is None if o.category == "landing_pad" else rec["url"].startswith("http")
        for k in ("position", "center", "size", "aabb_min", "aabb_max", "quat_xyzw", "yaw_deg", "pose", "in_area"):
            assert k in rec, k
    assert gt["camera"]["width"] == 640 and gt["survey"]["flight_z"] > 7.0


def test_ground_materials_follow_the_tiles():
    site = terrain_site()
    from drone_lab.sar.scene import terrain_face_materials  # imports Isaac Lab

    materials = terrain_face_materials(site, site.vertices, site.faces)
    assert len(materials) == len(site.faces) and set(materials.tolist()) <= set(GROUND_MATERIALS)
    centers = site.vertices[site.faces].mean(axis=1)

    def material_at(x: float, y: float) -> str:
        """Material of the highest of the faces around (x, y)."""
        nearest = np.argsort(np.hypot(centers[:, 0] - x, centers[:, 1] - y))[:20]
        return materials[nearest[np.argmax(centers[nearest, 2])]]

    for name, expected in (("hills", "grass"), ("pit", "soil"), ("stairs", "concrete"), ("rough", "gravel")):
        row, col = {tile: at for at, tile in site.tiles.items()}[name]
        x, y = site.area.x_min + (row + 0.5) * 10.0, site.area.y_min + (col + 0.5) * 10.0
        assert material_at(x, y) == expected, name
    assert material_at(-24.0, 10.0) == "grass"  # the border
    on_blocks = np.array([site.tile_of(x, y) == "blocks" for x, y, _ in centers])
    assert set(materials[on_blocks & (centers[:, 2] > 0.2)].tolist()) == {"concrete"}  # tops and walls
    assert "gravel" in set(materials[on_blocks & (centers[:, 2] < 0.01)].tolist())  # between the blocks
