"""The natural people: pose data, how they lie on the terrain, baked meshes (these need the characters in the cache)."""

from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np
import pytest

from _sar_site import check_inside_area, check_spacing, sar_scenario, terrain_site
from drone_lab.sar.assets import ASSETS, CLASS_IDS, asset_root, assets_of
from drone_lab.sar.natural_people import _SUPPORT_GAP, RESPONDER_ASSETS, RESPONDER_GROUP
from drone_lab.sar.people import (
    CELL,
    DATA_FILE,
    MIRROR_SUFFIX,
    POSES,
    RESPONDER_POSES,
    RESPONDER_TAGS,
    VICTIM_POSES,
    pose_geometry,
)
from drone_lab.sar.placement import pose_family
from drone_lab.sar.scenario import ScenarioCfg, generate_scenario
from drone_lab.sar.topdown import person_tag

SEEDS = (0, 1, 2)
PEOPLE = [spec.key for spec in assets_of("person")]

# SHA-256 of ground_truth.json of the T-pose sites, from before there were natural people.
TPOSE_GT_SHA256 = {
    0: "b37eb044b7511fcc63f61e317c5f29d145ff9423d5308e3a01d0ab56b67da492",
    1: "d4505fb1fdde9ca0045171744bf735a4582731678d88067b8efac0306a900f0f",
    2: "54f4d9cf1ba9ca880efafd0848764609928d81abf14faab075f9b76ceb4303b0",
}


def test_pose_data_is_up_to_date():
    baked = json.loads(DATA_FILE.read_text())["poses"]
    assert baked == {k: p.digest() for k, p in POSES.items()}, "run drone_lab.sar.people --write-data"


@pytest.mark.parametrize("person", PEOPLE)
def test_pose_shapes_are_plausible(person):
    heights = {"lying": (0.25, 0.6), "sitting": (0.75, 1.1), "standing": (1.5, 2.05)}
    for pose in POSES:
        g = pose_geometry(person, pose)
        lo, hi = np.asarray(g.bbox_min), np.asarray(g.bbox_max)
        assert abs(lo[2]) < 1e-9 and np.allclose(lo[:2], -hi[:2], atol=2e-4), pose  # origin at the bottom centre
        assert np.nanmin(g.underside) < 0.005 and np.nanmax(g.underside) <= hi[2] + 1e-3, pose
        nx, ny = g.underside.shape
        assert g.origin[0] <= lo[0] + 1e-9 and g.origin[0] + nx * CELL >= hi[0] - 1e-9, pose
        assert g.origin[1] <= lo[1] + 1e-9 and g.origin[1] + ny * CELL >= hi[1] - 1e-9, pose
        low, high = heights[pose_family(pose)]
        assert low < hi[2] < high, (pose, hi[2])
        assert abs(np.linalg.norm(g.face) - 1.0) < 0.01, (pose, g.face)
        if pose_family(pose) != "lying":  # they look ahead (-Y), not at the ground or the sky
            assert g.face[1] < -0.6 and abs(g.face[2]) < 0.6, (pose, g.face)


def test_the_face_looks_forward_in_the_recovery_position():
    face = pose_geometry("female_business_02", "lying_side").face
    assert face[0] < -0.9 and face[2] > -0.3, face


def test_pose_names_and_roles():
    bases = [k for k in POSES if not k.endswith(MIRROR_SUFFIX)]
    assert sorted(POSES) == sorted(bases + [k + MIRROR_SUFFIX for k in bases])
    assert {POSES[k].tag for k in VICTIM_POSES} == {"lying", "on side", "sitting", "waving"}
    assert set(RESPONDER_TAGS) == {"looking", "pointing", "walking"}


@pytest.mark.parametrize("key", [k for k in POSES if not k.endswith(MIRROR_SUFFIX)])
def test_mirrored_poses_are_mirror_images(key):
    """The same box, with the face and the under-side reflected left to right."""
    a, b = POSES[key], POSES[key + MIRROR_SUFFIX]
    assert (a.role, a.tag, a.clip, a.frame, a.mirror, b.mirror) == (b.role, b.tag, b.clip, b.frame, False, True)
    for person in PEOPLE:
        g, m = pose_geometry(person, a.key), pose_geometry(person, b.key)
        assert np.allclose(g.size, m.size, atol=0.03), (person, g.size, m.size)
        # 15 deg of tolerance, because the head comes to rest on the ground by itself on either side
        cos = float(np.dot(g.face, np.multiply(m.face, (-1, 1, 1))))
        assert cos > math.cos(math.radians(15.0)), (person, g.face, m.face)
        assert min(_mirrored_overlap(g, m), _mirrored_overlap(m, g)) > 0.9, person


def _mirrored_overlap(g, m) -> float:
    """Share of the body squares of ``g`` whose reflection (x -> -x) is a body square of ``m``."""
    ix, iy = np.nonzero(~np.isnan(g.underside))
    jx = np.floor((-(g.origin[0] + (ix + 0.5) * CELL) - m.origin[0]) / CELL).astype(int)
    jy = np.floor((g.origin[1] + (iy + 0.5) * CELL - m.origin[1]) / CELL).astype(int)
    inside = (jx >= 0) & (jx < m.underside.shape[0]) & (jy >= 0) & (jy < m.underside.shape[1])
    hit = np.zeros(len(ix), dtype=bool)
    hit[inside] = ~np.isnan(m.underside[jx[inside], jy[inside]])
    return float(hit.mean())


@pytest.mark.skipif("ISAACSIM_ASSET_ROOT" in os.environ, reason="the ground truth contains the asset root")
@pytest.mark.parametrize("seed", TPOSE_GT_SHA256)
def test_tpose_sites_are_unchanged(seed):
    gt = sar_scenario(seed, "tpose").ground_truth("/World/sar")
    assert "people_style" not in gt["scenario_cfg"]
    assert hashlib.sha256(json.dumps(gt, indent=1).encode()).hexdigest() == TPOSE_GT_SHA256[seed]


@pytest.mark.parametrize("seed", SEEDS)
def test_natural_keeps_the_rest_of_the_site(seed):
    def other_objects(scenario) -> list:
        return [(o.name, o.asset, o.center, o.yaw) for o in scenario.objects if o.category != "person"]

    tpose, natural = sar_scenario(seed, "tpose"), sar_scenario(seed)
    assert other_objects(tpose) == other_objects(natural)
    victims = [o for o in natural.by_category("person") if o.group != RESPONDER_GROUP]
    before = {o.name: o for o in tpose.by_category("person")}
    assert [o.name for o in victims] == list(before)
    for o in victims:  # the same character, at most 1 m away
        old = before[o.name]
        assert o.asset == old.asset and math.dist(o.center[:2], old.center[:2]) <= 1.0 + 1e-6, o.name
    responders = [o for o in natural.objects if o.group == RESPONDER_GROUP]
    assert 2 <= len(responders) <= 3
    assert natural.objects[-len(responders) :] == responders
    assert natural.ground_truth()["scenario_cfg"]["people_style"] == "natural"


def test_natural_poses_labels_and_roles():
    heights = {"lying": (0.25, 0.65), "sitting": (0.7, 1.15), "standing": (1.45, 2.15)}
    seen = set()
    for seed in range(6):
        sc = sar_scenario(seed)
        people = sc.by_category("person")
        assert [o.name for o in people] == [f"person_{i:02d}" for i in range(len(people))], seed
        for o in people:
            assert o.pose in POSES and o.labeled, (seed, o.name)
            if o.group == RESPONDER_GROUP:
                assert o.pose in RESPONDER_POSES and o.asset in RESPONDER_ASSETS, (seed, o.name, o.pose)
            else:
                assert o.pose in VICTIM_POSES, (seed, o.name, o.pose)
            low, high = heights[pose_family(o.pose)]
            assert low < o.aabb_max[2] - o.aabb_min[2] < high, (seed, o.name, o.pose)
            x, y, z, w = o.quat_xyzw  # only a heading, the pose is in the mesh
            assert abs(x) < 1e-12 and abs(y) < 1e-12 and abs(math.atan2(2 * z * w, 1 - 2 * z * z) - o.yaw) < 1e-9
            seen.add(o.pose)
        responder_tags = [POSES[o.pose].tag for o in people if o.group == RESPONDER_GROUP]
        assert len(set(responder_tags)) == len(responder_tags), (seed, "two responders do the same")
        for rec in sc.ground_truth()["objects"]:
            if rec["category"] == "person":
                assert (rec["class"], rec["class_id"]) == ("person", CLASS_IDS["person"]) and rec["pose"] in POSES
    assert {POSES[k].tag for k in seen} == {p.tag for p in POSES.values()}, seen
    assert {k.endswith(MIRROR_SUFFIX) for k in seen} == {True, False}, seen


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_natural_people_rest_on_the_terrain_and_not_inside_blocks(seed):
    """Measured on a grid three times finer than the generator's."""
    offsets = ((np.arange(3) + 0.5) / 3.0 - 0.5) * CELL
    du, dv = (v.ravel() for v in np.meshgrid(offsets, offsets, indexing="ij"))
    for o in sar_scenario(seed).by_category("person"):
        g = pose_geometry(o.asset, o.pose)
        under = g.underside * o.scale
        ix, iy = np.nonzero(~np.isnan(under))
        px = (g.origin[0] + (ix[:, None] + 0.5) * CELL + du) * o.scale
        py = (g.origin[1] + (iy[:, None] + 0.5) * CELL + dv) * o.scale
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        x, y = o.center[0] + c * px - s * py, o.center[1] + s * px + c * py
        terrain = terrain_site().heights(np.column_stack([x.ravel(), y.ravel()])).reshape(px.shape)
        assert np.all(np.isfinite(terrain)), o.name
        body = o.ground_z + under[ix, iy][:, None]
        assert np.max(terrain - body) <= 0.01, (o.name, "terrain inside the body")
        carries = under[ix, iy] <= 0.02 * o.scale
        assert np.min(body[carries] - terrain[carries]) <= 0.02, (o.name, "does not rest on its support")
        drop = o.ground_z - terrain[carries, 4]  # sample 4 is the middle of the square
        assert np.max(drop) <= _SUPPORT_GAP[pose_family(o.pose)] + 1e-6, (o.name, o.pose, np.max(drop))
        assert abs(o.aabb_min[2] - o.ground_z) < 1e-9 and abs(o.position[2] - o.ground_z) < 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_natural_spacing_and_area(seed):
    sc = sar_scenario(seed)
    check_spacing(sc)
    (pad,) = sc.by_category("landing_pad")
    for o in sc.by_category("person"):
        to_pad = math.dist(o.center[:2], pad.center[:2])
        if o.group == RESPONDER_GROUP and to_pad < 8.0:  # by the pad, on the border
            assert to_pad >= sc.cfg.apron_half * 1.2 + o.radius - 1e-6
        else:
            check_inside_area(sc, o)


def test_natural_people_are_deterministic():
    def ground_truth() -> str:
        cfg = ScenarioCfg(seed=4, people_style="natural")
        return json.dumps(generate_scenario(cfg, site=terrain_site()).ground_truth(), sort_keys=True)

    first = ground_truth()
    np.random.seed(7)
    assert ground_truth() == first


def test_unknown_people_style_is_refused():
    with pytest.raises(ValueError, match="people_style"):
        generate_scenario(ScenarioCfg(seed=4, people_style="dancing"), site=terrain_site())


def test_seed0_natural_people():
    """Seed 0 is the demo site: every victim pose, person_08 in the crater, responders by the forklift and the pad."""
    sc = sar_scenario(0)
    people = {o.name: o for o in sc.by_category("person")}
    assert people["person_08"].pose.startswith("lying") and people["person_08"].ground_z < -1.2
    assert {person_tag(o) for o in people.values() if o.group is None} == {"lying", "on side", "sitting", "waving"}
    responders = [o for o in people.values() if o.group]
    vehicle, pad = sc.by_category("vehicle")[0], sc.by_category("landing_pad")[0]
    assert min(math.dist(o.center[:2], vehicle.center[:2]) for o in responders) < 4.5
    assert min(math.dist(o.center[:2], pad.center[:2]) for o in responders) < 7.0


@pytest.fixture
def make_baker(tmp_path):
    """Makes bakers that write to the same folder, from the characters in the asset cache."""
    assets = pytest.importorskip("isaaclab.utils.assets")
    pytest.importorskip("pxr")
    from drone_lab.sar.asset_cache import asset_cache_dir
    from drone_lab.sar.pose_baking import PoseBaker

    cache = asset_cache_dir()
    downloads = os.path.join(cache or "", "https", asset_root().split("://", 1)[-1], "Isaac", "People", "Characters")
    if not cache or not os.path.isdir(downloads):
        pytest.skip("the characters are not in the asset cache")

    def fetch(url: str) -> str:
        try:
            return assets.retrieve_file_path(url, download_dir=cache)
        except (OSError, RuntimeError) as exc:
            pytest.skip(f"assets not available ({exc})")

    return lambda: PoseBaker(fetch, asset_root(), str(tmp_path))


def test_baked_shapes_match_the_pose_data(make_baker):
    from drone_lab.sar.pose_baking import geometry_record

    baker, spec = make_baker(), ASSETS["female_business_02"]
    for pose in ("sitting", "lying_side_mirrored", "walking"):
        baked, expected = geometry_record(baker.pose(spec.path, pose)), pose_geometry(spec.key, pose)
        assert np.allclose(baked["bbox_min"], expected.bbox_min, atol=1e-3), pose
        assert np.allclose(baked["bbox_max"], expected.bbox_max, atol=1e-3), pose


def test_baked_file_is_static_complete_and_used_again(make_baker):
    from pxr import Sdf, Usd, UsdGeom

    spec = ASSETS["female_business_02"]
    path = make_baker().usd(spec.key, spec.path, "sitting")
    assert make_baker().usd(spec.key, spec.path, "sitting") == path  # another process has other copies of the assets

    stage = Usd.Stage.Open(path)
    types = {p.GetTypeName() for p in stage.Traverse()}
    assert "Skeleton" not in types and "SkelRoot" not in types, types
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert meshes and all("SkelBindingAPI" not in p.GetAppliedSchemas() for p in meshes)
    files = [
        a.Get().path
        for p in stage.Traverse()
        for a in p.GetAttributes()
        if a.GetTypeName() == Sdf.ValueTypeNames.Asset and a.Get()
    ]
    textures = [f for f in files if f.endswith(".png")]
    assert textures and all(os.path.isfile(f) for f in textures), textures[:3]
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetDefaultPrim())
    aligned, expected = box.ComputeAlignedRange(), pose_geometry(spec.key, "sitting")
    assert np.allclose(aligned.GetMin(), expected.bbox_min, atol=2e-3)
    assert np.allclose(aligned.GetMax(), expected.bbox_max, atol=2e-3)
