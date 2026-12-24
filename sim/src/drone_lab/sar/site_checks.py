"""Does the site in the simulator match the generated one? Checks of the USD stage and of rendered frames."""

from __future__ import annotations

import math

import numpy as np

from .camera import world_to_pixel
from .labels import InstanceBox
from .scenario import Scenario, SceneObject, TerrainSite


def check_stage(scenario: Scenario, site: TerrainSite) -> tuple[dict, dict[str, np.ndarray]]:
    """Sizes, positions and labels of the spawned objects, how the people rest on the ground, and the terrain mesh.

    Also returns the mesh points (N, 3) of every person in the world, by name.
    """
    import isaaclab.sim as sim_utils

    stage = sim_utils.get_current_stage()
    rows: list[dict] = []
    mismatched_labels = []
    people_points: dict[str, np.ndarray] = {}
    for o in scenario.objects:
        prim = stage.GetPrimAtPath(o.prim_path())
        if not prim.IsValid():
            rows.append({"name": o.name, "error": "missing prim"})
            continue
        if o.category == "person":
            people_points[o.name] = _mesh_points(prim)
        row = _check_object(o, prim, site, people_points.get(o.name))
        rows.append(row)
        labels = row["labels"]
        wrong = bool(labels) if o.category == "tree" else labels.get("class") != [o.category]  # trees have no label
        if wrong:
            mismatched_labels.append(o.name)

    # the foliage of the trees is not in their expected boxes
    errors = [r["max_box_error_m"] for r in rows if "error" not in r and not r["name"].startswith("tree")]
    people = [r for r in rows if r["name"].startswith("person")]
    checks = _check_terrain(site) | {
        "objects": rows,
        "max_box_error_m_excluding_trees": max(errors, default=0.0),
        "people_on_terrain": {
            "people": len(people),
            "min_clearance_m": min((r["min_clearance_m"] for r in people), default=None),
            "people_sinking_over_1cm": [r["name"] for r in people if r["below_terrain_pts"]],
            "people_without_contact": [r["name"] for r in people if not r["contact_pts"]],
            "max_bottom_minus_ground_m": max((abs(r["bottom_minus_ground_m"]) for r in people), default=None),
        },
        "label_mismatches": mismatched_labels,
        "objects_with_descendant_labels": [r["name"] for r in rows if r.get("descendant_labels")],
    }
    return checks, people_points


def _check_terrain(site: TerrainSite) -> dict:
    from drone_lab.tasks.survey.mdp.terrain_utils import terrain_mesh_from_stage

    mesh = terrain_mesh_from_stage("/World/ground")
    if mesh is None:
        return {}
    vertices, faces = mesh
    same_shape = vertices.shape == site.vertices.shape and faces.shape == site.faces.shape
    return {
        "terrain": {
            "stage_vertices": len(vertices),
            "cpu_vertices": len(site.vertices),
            "same_shape": same_shape,
            "max_abs_diff_m": float(np.abs(vertices - site.vertices).max()) if same_shape else None,
        }
    }


def _check_object(o: SceneObject, prim, site: TerrainSite, points: np.ndarray | None) -> dict:
    """``points`` are the mesh points of a person, None for other objects."""
    from pxr import Usd, UsdGeom

    import isaaclab.sim as sim_utils

    if points is not None:
        # in the frame of the person, from the mesh points: the extents stored with the characters are about 0.15 m
        # too big, and a world box around a turned body is smaller than the one around its turned box
        d, c, s = points - np.array(o.center), math.cos(o.yaw), math.sin(o.yaw)
        local = np.column_stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c, d[:, 2]])
        lo, hi = local.min(0), local.max(0)
        expected_lo, expected_hi = -np.array(o.half_extents), np.array(o.half_extents)
        bottom = float(lo[2] + o.center[2])
    else:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        expected_lo, expected_hi = np.array(o.aabb_min), np.array(o.aabb_max)
        bottom = float(lo[2])
    row = {
        "name": o.name,
        "asset": o.asset,
        "pose": o.pose,
        "frame": "world AABB (USD bounds)" if points is None else "yawed object frame (mesh points)",
        "expected_size": [round(float(v), 3) for v in expected_hi - expected_lo],
        "stage_size": [round(float(v), 3) for v in hi - lo],
        "max_box_error_m": round(float(max(np.abs(lo - expected_lo).max(), np.abs(hi - expected_hi).max())), 3),
        "bottom_minus_ground_m": round(bottom - o.ground_z, 3),
        "labels": sim_utils.get_labels(prim),
        "descendant_labels": sum(1 for p in Usd.PrimRange(prim) if p != prim and sim_utils.get_labels(p)),
    }
    if points is not None:
        clearance = points[:, 2] - site.heights(points[:, :2])
        row["min_clearance_m"] = round(float(np.nanmin(clearance)), 3)
        row["below_terrain_pts"] = int(np.sum(clearance < -0.01))
        row["contact_pts"] = int(np.sum(np.abs(clearance) <= 0.02))
    return row


def _mesh_points(prim) -> np.ndarray:
    """World positions (N, 3) of all mesh points under ``prim``."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for p in Usd.PrimRange(prim):
        points = UsdGeom.Mesh(p).GetPointsAttr().Get() if p.IsA(UsdGeom.Mesh) else None
        if points is not None and len(points):
            m = np.array(cache.GetLocalToWorldTransform(p)).T
            out.append(np.asarray(points, dtype=np.float64) @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(out)


def check_labels(boxes: list[InstanceBox], scenario: Scenario) -> dict:
    """Compare the classes in a frame with those of the same objects in the scenario."""
    category = {o.name: o.category for o in scenario.objects}
    correct, wrong, unknown = 0, [], []
    for b in boxes:
        if b.name not in category:
            unknown.append({"name": b.name, "label": b.label})
        elif category[b.name] == b.label:
            correct += 1
        else:
            wrong.append({"name": b.name, "label": b.label, "expected": category[b.name]})
    return {"objects_seen": len(boxes), "correct": correct, "wrong": wrong, "not_in_site": unknown}


def check_person_boxes(boxes: list[InstanceBox], frame: dict, people_points: dict[str, np.ndarray]) -> list[dict]:
    """Overlap (IoU) of every person's box in a frame with the box of the projected mesh points.

    ``frame`` is a result of ``read_camera``. An IoU near 1 means that the label covers exactly the posed body.
    """
    h, w = frame["rgb"].shape[:2]
    out = []
    for b in boxes:
        if b.label != "person" or b.name not in people_points:
            continue
        uv, depth = world_to_pixel(people_points[b.name], frame["pos_w"], frame["quat_w_ros"], frame["K"])
        uv = uv[depth > 0]
        if not len(uv):
            continue
        lo = np.clip(np.floor(uv.min(axis=0)), 0, [w - 1, h - 1])
        hi = np.clip(np.ceil(uv.max(axis=0)) - 1, 0, [w - 1, h - 1])
        mx0, my0, mx1, my1 = (int(v) for v in (*lo, *hi))
        sx0, sy0, sx1, sy1 = b.bbox_xyxy
        overlap = max(0, min(sx1, mx1) - max(sx0, mx0) + 1) * max(0, min(sy1, my1) - max(sy0, my0) + 1)
        union = (sx1 - sx0 + 1) * (sy1 - sy0 + 1) + (mx1 - mx0 + 1) * (my1 - my0 + 1) - overlap
        out.append({"name": b.name, "iou_seg_vs_mesh": round(overlap / union, 3), "mesh_box": [mx0, my0, mx1, my1]})
    return out
