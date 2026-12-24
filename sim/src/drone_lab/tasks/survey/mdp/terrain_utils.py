"""Reads the terrain mesh back from the USD stage. Needs ``pxr`` and a scene."""

from __future__ import annotations

import numpy as np


def terrain_mesh_from_stage(prim_path: str = "/World/ground") -> tuple[np.ndarray, np.ndarray] | None:
    """Vertices ``(V, 3)`` in the world frame and triangles ``(F, 3)`` of the first mesh under ``prim_path``.

    It is the mesh Isaac Lab's ray caster hits. None if there is no mesh.
    """
    from pxr import Usd, UsdGeom

    import isaaclab.sim as sim_utils

    prim = sim_utils.get_first_matching_child_prim(prim_path, lambda p: p.GetTypeName() == "Mesh")
    if prim is None or not prim.IsValid():
        return None
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    points = points @ world[:3, :3].T + world[:3, 3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if np.all(counts == 3):
        return points, indices.reshape(-1, 3)
    # cut every polygon into a fan of triangles
    polygons = np.split(indices, np.cumsum(counts)[:-1])
    fans = [(p[0], p[k], p[k + 1]) for p in polygons for k in range(1, len(p) - 1)]
    return points, np.asarray(fans, dtype=np.int64).reshape(-1, 3)
