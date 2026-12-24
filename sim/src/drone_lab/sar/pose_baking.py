"""Bake a pose of :mod:`drone_lab.sar.people` into a static copy of a character, on the CPU with ``pxr``.

The clips were made for another skeleton (the Biped rig) than the characters have, and Isaac Lab's apps do not load the
extension that retargets them (``omni.anim.graph``). So it is done here, for one frame of a clip. All matrices are for
row vectors, as in USD: ``point @ matrix``.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .people import CELL, POSES, Axis, Ground, Layer, PoseSpec, Turn, mirror_joint

ANIMATIONS_DIR = "Isaac/People/Animations"
BIPED_RIG = "Isaac/People/Characters/Biped_Setup.usd"

# Biped joint -> character joint, for what exists on both sides of the body.
# The Biped's first finger joint is in the palm, so its second is the character's first.
_SIDE_JOINTS = {
    "UpLeg": "Thigh",
    "LoLeg": "Calf",
    "Ankle": "Foot",
    "Ball": "ToeBase",
    "Clavicle": "Clavicle",
    "UpArm": "Upperarm",
    "LoArm": "Forearm",
    "Wrist": "Hand",
    **{f"ThumbFinger{k}": f"Thumb{k}" for k in (1, 2, 3)},
    **{f"IndexFinger{k + 1}": f"Index{k}" for k in (1, 2, 3)},
    **{f"MiddleFinger{k + 1}": f"Mid{k}" for k in (1, 2, 3)},
    **{f"RingFinger{k + 1}": f"Ring{k}" for k in (1, 2, 3)},
    **{f"PinkyFinger{k + 1}": f"Pinky{k}" for k in (1, 2, 3)},
}
JOINT_MAP = {
    "Pelvis": "Hip",
    "Spine1": "Waist",
    "Spine2": "Spine01",  # Spine3 has no partner, the characters have one spine joint less
    "Chest": "Spine02",
    "Neck1": "NeckTwist01",
    "Neck2": "NeckTwist02",
    "Head": "Head",
    **{f"{side}_{biped}": f"{side}_{joint}" for side in ("L", "R") for biped, joint in _SIDE_JOINTS.items()},
}

# The Biped is Y up and faces +Z, the characters are Z up and face -Y.
_TO_Z_UP = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

_SKEL_PROPERTIES = (
    "skel:skinningMethod",
    "primvars:skel:jointIndices",
    "primvars:skel:jointWeights",
    "primvars:skel:geomBindTransform",
    "primvars:skel:skinningMethod",
    "skel:skeleton",
    "skel:joints",
    "skel:animationSource",
    "skel:blendShapes",
    "skel:blendShapeTargets",
)


def _rotation(axis: Axis, degrees: float) -> np.ndarray:
    """Row-vector rotation matrix about ``axis``."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    t = math.radians(degrees)
    return (np.eye(3) + math.sin(t) * k + (1.0 - math.cos(t)) * (k @ k)).T


def _matrices(values) -> np.ndarray:
    return np.array([np.array(m) for m in values], dtype=np.float64)


def _index_by_name(joints: list[str]) -> dict[str, int]:
    return {joint.rsplit("/", 1)[-1]: i for i, joint in enumerate(joints)}


def _forward_kinematics(local: np.ndarray, parents: list[int]) -> np.ndarray:
    """World transforms (J, 4, 4) from local ones. Parents come before their children."""
    world = np.empty_like(local)
    for i, p in enumerate(parents):
        world[i] = local[i] if p < 0 else local[i] @ world[p]
    return world


def _skeleton(stage):
    """(prim, UsdSkel.Skeleton, joint paths, parent indices) of the stage's first skeleton."""
    from pxr import UsdSkel

    prim = next(p for p in stage.Traverse() if p.GetTypeName() == "Skeleton")
    skel = UsdSkel.Skeleton(prim)
    joints = skel.GetJointsAttr().Get()
    return prim, skel, list(joints), list(UsdSkel.Topology(joints).GetParentIndices())


class SourceRig:
    """The Biped rig and the clips made for it."""

    def __init__(self, rig_path: str, clip_paths: dict[str, str]):
        from pxr import Usd

        stage = Usd.Stage.Open(rig_path)
        _, skel, self.joints, self.parents = _skeleton(stage)
        self.rest_local = _matrices(skel.GetRestTransformsAttr().Get())
        self.index = _index_by_name(self.joints)
        self.rest_world = _forward_kinematics(self.rest_local, self.parents) @ _TO_Z_UP
        self.clip_paths = clip_paths

    def _local(self, clip: str, frame: float) -> np.ndarray:
        """Local joint transforms of a clip frame. What the clip leaves out comes from the rest pose."""
        from pxr import Gf, Usd, UsdSkel, Vt

        stage = Usd.Stage.Open(self.clip_paths[clip])
        prim = next(p for p in stage.Traverse() if p.GetTypeName() == "SkelAnimation")
        anim = UsdSkel.Animation(prim)
        if list(anim.GetJointsAttr().Get()) != self.joints:
            raise ValueError(f"{clip}: joints differ from the Biped rig")
        rest = UsdSkel.DecomposeTransforms(Vt.Matrix4dArray([Gf.Matrix4d(m.tolist()) for m in self.rest_local]))
        attributes = (anim.GetTranslationsAttr(), anim.GetRotationsAttr(), anim.GetScalesAttr())
        parts = [a.Get(Usd.TimeCode(frame)) or r for a, r in zip(attributes, rest, strict=True)]
        return _matrices(UsdSkel.MakeTransforms(*parts))

    def world(self, clip: str, frame: float, layers: tuple[Layer, ...] = ()) -> np.ndarray:
        """World joint transforms (z up) of a clip frame, with the joints of ``layers`` from other clips."""
        local = self._local(clip, frame)
        for layer in layers:
            other = self._local(layer.clip, layer.frame)
            for name in layer.joints:
                local[self.index[name]] = other[self.index[name]]
        return _forward_kinematics(local, self.parents) @ _TO_Z_UP

    def digest(self) -> str:
        """Hash of the content of the rig and the clips, which does not depend on where the files are."""
        h = hashlib.sha1("|".join(self.joints).encode())
        h.update(np.ascontiguousarray(self.rest_local).tobytes())
        for clip in sorted(self.clip_paths):
            h.update(Path(self.clip_paths[clip]).read_bytes())
        return h.hexdigest()


@dataclass
class SkinnedMesh:
    """A mesh of a character with its N points and the k joints that move each of them."""

    path: str
    points: np.ndarray
    normals: np.ndarray
    joints: np.ndarray  # (N, k) joint indices
    weights: np.ndarray  # (N, k), each row sums to 1
    dominant: np.ndarray  # (N,) the joint with the largest weight


@dataclass
class PosedMesh:
    path: str  # prim path in the character's file
    points: np.ndarray
    normals: np.ndarray


@dataclass
class PosedCharacter:
    """A character in a pose, with its origin at the bottom centre of the box."""

    meshes: list[PosedMesh]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    face: np.ndarray  # unit vector the face looks along


class CharacterRig:
    """A character: skeleton, T-pose and skinned meshes."""

    def __init__(self, usd_path: str):
        from pxr import Usd, UsdGeom

        self.path = usd_path
        stage = Usd.Stage.Open(usd_path)
        if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-6 or UsdGeom.GetStageUpAxis(stage) != "Z":
            raise ValueError(f"{usd_path}: expected a character in metres with z up")
        prim, skel, self.joints, self.parents = _skeleton(stage)
        self.index = _index_by_name(self.joints)
        self.ref_local = _matrices(prim.GetAttribute("controlRig:retargetTransforms").Get())
        self.ref_world = _forward_kinematics(self.ref_local, self.parents)
        self.bind = _matrices(skel.GetBindTransformsAttr().Get())
        self.meshes = [self._read_mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]

    @staticmethod
    def _read_mesh(prim) -> SkinnedMesh:
        from pxr import UsdGeom, UsdSkel

        mesh, binding = UsdGeom.Mesh(prim), UsdSkel.BindingAPI(prim)
        if binding.GetJointsAttr().HasAuthoredValue():
            raise ValueError(f"{prim.GetPath()}: expected joint indices in the order of the skeleton")
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        geom_bind = binding.GetGeomBindTransformAttr().Get()
        if geom_bind is not None:
            points = (np.c_[points, np.ones(len(points))] @ np.array(geom_bind))[:, :3]
        indices = binding.GetJointIndicesPrimvar()
        k = indices.GetElementSize()
        joints = np.asarray(indices.Get(), dtype=np.int64).reshape(-1, k)
        weights = np.asarray(binding.GetJointWeightsPrimvar().Get(), dtype=np.float64).reshape(-1, k)
        return SkinnedMesh(
            path=str(prim.GetPath()),
            points=points,
            normals=np.asarray(mesh.GetNormalsAttr().Get(), dtype=np.float64),
            joints=joints,
            weights=weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12),
            dominant=joints[np.arange(len(joints)), weights.argmax(axis=1)],
        )

    def digest(self) -> str:
        """Hash of the skeleton and the meshes, which does not depend on where the file is."""
        h = hashlib.sha1("|".join(self.joints).encode())
        for a in (self.bind, self.ref_local):
            h.update(np.ascontiguousarray(a).tobytes())
        for m in self.meshes:
            h.update(m.path.encode())
            for a in (m.points, m.normals, m.joints, m.weights):
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def pose(self, rig: SourceRig, spec: PoseSpec) -> PosedCharacter:
        lay = np.eye(3)
        for axis, degrees in spec.lay:
            lay = lay @ _rotation(axis, degrees)
        world = self._retarget(rig, rig.world(spec.clip, spec.frame, spec.layers), spec.mirror)
        for edit in spec.edits:
            if isinstance(edit, Turn):
                self._turn(world, edit.joint, edit.axis, edit.degrees)
            else:
                self._turn(world, edit.joint, edit.axis, self._angle_to_ground(world, edit, lay))
        skinned = self._skin(world)
        points = np.concatenate([p for p, _ in skinned]) @ lay
        lo, hi = points.min(axis=0), points.max(axis=0)
        shift = -np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
        meshes = [PosedMesh(m.path, p @ lay + shift, n @ lay) for m, (p, n) in zip(self.meshes, skinned, strict=True)]
        head = self.index["Head"]  # it faces -Y in the T-pose
        face = np.array([0.0, -1.0, 0.0]) @ np.linalg.inv(self.ref_world[head][:3, :3]) @ world[head][:3, :3]
        return PosedCharacter(meshes, lo + shift, hi + shift, face @ lay)

    def _retarget(self, rig: SourceRig, source_world: np.ndarray, mirror: bool) -> np.ndarray:
        """World joint transforms of this character in the pose of the Biped, or in its mirror image.

        Each joint turns as far from its T-pose as the Biped's joint does. The bones keep their length.
        """
        flip = np.diag([-1.0, 1.0, 1.0])
        turned = {}
        for biped, joint in JOINT_MAP.items():
            biped = mirror_joint(biped) if mirror else biped
            if biped in rig.index and joint in self.index:
                i = rig.index[biped]
                turn = np.linalg.inv(rig.rest_world[i][:3, :3]) @ source_world[i][:3, :3]
                turned[self.index[joint]] = flip @ turn @ flip if mirror else turn
        hip, pelvis = self.index["Hip"], rig.index["Pelvis"]
        leg_ratio = self.ref_world[hip][3, 2] / rig.rest_world[pelvis][3, 2]
        move = source_world[pelvis][3, :3] - rig.rest_world[pelvis][3, :3]
        if mirror:
            move = move @ flip

        world = np.zeros_like(self.ref_local)
        for j, parent in enumerate(self.parents):
            local = self.ref_local[j]
            if parent < 0:
                world[j] = local
                continue
            if j == hip:
                position = self.ref_world[hip][3, :3] + leg_ratio * move
            else:
                position = local[3, :3] @ world[parent][:3, :3] + world[parent][3, :3]
            rotation = self.ref_world[j][:3, :3] @ turned[j] if j in turned else local[:3, :3] @ world[parent][:3, :3]
            world[j][:3, :3], world[j][3, :3], world[j][3, 3] = rotation, position, 1.0
        return world

    def _subtree(self, joint: str) -> list[int]:
        """Indices of a joint and every joint below it."""
        found = {self.index[joint]}
        for j, parent in enumerate(self.parents):  # parents come first
            if parent in found:
                found.add(j)
        return sorted(found)

    def _turn(self, world: np.ndarray, joint: str, axis: Axis, degrees: float) -> None:
        """Rotate a joint and everything below it, in place."""
        rotation = _rotation(axis, degrees)
        pivot = world[self.index[joint]][3, :3].copy()
        for j in self._subtree(joint):
            world[j][:3, :3] = world[j][:3, :3] @ rotation
            world[j][3, :3] = (world[j][3, :3] - pivot) @ rotation + pivot

    def _angle_to_ground(self, world: np.ndarray, edit: Ground, lay: np.ndarray) -> float:
        """The angle [deg] at which a :class:`Ground` edit brings its part to the ground, by bisection."""
        moving = self._subtree(edit.measure)
        if edit.reference:
            reference = [self.index[name] for name in edit.reference if name in self.index]
        else:
            turned = self._subtree(edit.joint)
            reference = [j for j in range(len(self.joints)) if j not in turned]
        target = self._lowest(world, reference, lay) + edit.offset

        def gap(degrees: float) -> float:
            trial = world.copy()
            self._turn(trial, edit.joint, edit.axis, degrees)
            return self._lowest(trial, moving, lay) - target

        lo, hi = edit.limits
        gap_lo, gap_hi = gap(lo), gap(hi)
        if gap_lo * gap_hi > 0:  # it touches nowhere within the limits: take the closer end
            return lo if abs(gap_lo) < abs(gap_hi) else hi
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            gap_mid = gap(mid)
            if gap_mid * gap_lo > 0:
                lo, gap_lo = mid, gap_mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _lowest(self, world: np.ndarray, joints: list[int], lay: np.ndarray) -> float:
        """Lowest point of the skin that mostly follows ``joints``, after the body is laid down."""
        parts = self._skin(world, joints)
        return min(float((points @ lay)[:, 2].min()) for points, _ in parts if len(points))

    def _skin(self, world: np.ndarray, joints: list[int] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        """Linear blend skinning: (points, normals) of each mesh, or only of the skin that mostly follows ``joints``."""
        skinning = np.linalg.inv(self.bind) @ world
        out = []
        for m in self.meshes:
            chosen = slice(None) if joints is None else np.isin(m.dominant, joints)
            points = np.c_[m.points[chosen], np.ones(len(m.points[chosen]))]
            normals, indices, weights = m.normals[chosen], m.joints[chosen], m.weights[chosen]
            new_points, new_normals = np.zeros((len(points), 3)), np.zeros((len(points), 3))
            for k in range(indices.shape[1]):
                s = skinning[indices[:, k]]
                new_points += weights[:, k : k + 1] * np.einsum("ni,nij->nj", points, s)[:, :3]
                new_normals += weights[:, k : k + 1] * np.einsum("ni,nij->nj", normals, s[:, :3, :3])
            new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1, keepdims=True), 1e-12)
            out.append((new_points, new_normals))
        return out


def write_posed_usd(character_usd: str, posed: PosedCharacter, out_path: str, metadata: dict) -> None:
    """Write a copy of a character that stays in the pose: same meshes and materials, no skeleton."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    layer = Sdf.Layer.CreateAnonymous(".usd")
    source = Sdf.Layer.FindOrOpen(character_usd)
    if source.subLayerPaths or source.externalReferences:
        layer.TransferContent(Usd.Stage.Open(source).Flatten())
    else:  # copied as it is, which keeps Kit's own metadata
        layer.TransferContent(source)
    _make_asset_paths_absolute(layer, character_usd)

    stage = Usd.Stage.Open(layer)
    meshes = {m.path: m for m in posed.meshes}
    for prim in list(stage.Traverse()):
        if prim.GetTypeName() == "Skeleton":
            stage.RemovePrim(prim.GetPath())
            continue
        if prim.GetTypeName() == "SkelRoot":
            prim.SetTypeName("Xform")
        for name in _SKEL_PROPERTIES:
            if prim.HasProperty(name):
                prim.RemoveProperty(name)
        if "SkelBindingAPI" in prim.GetAppliedSchemas():
            prim.RemoveAPI(Usd.SchemaRegistry.GetTypeFromSchemaTypeName("SkelBindingAPI"))
        posed_mesh = meshes.get(str(prim.GetPath()))
        if posed_mesh is not None:
            mesh = UsdGeom.Mesh(prim)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(posed_mesh.points.astype(np.float32)))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(posed_mesh.normals.astype(np.float32)))
            lo, hi = posed_mesh.points.min(axis=0), posed_mesh.points.max(axis=0)
            mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    if stage.GetPrimAtPath("/Render"):
        stage.RemovePrim("/Render")
    layer.customLayerData = {"drone_lab": metadata}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = f"{out_path}.{os.getpid()}.tmp.usd"  # another process may be writing the same file
    if not layer.Export(tmp):
        raise RuntimeError(f"could not write {tmp}")
    os.replace(tmp, out_path)


def _make_asset_paths_absolute(layer, character_usd: str) -> None:
    """Make the texture paths work from any folder."""
    from pxr import Ar, UsdUtils

    anchor = Ar.ResolvedPath(os.path.abspath(character_usd))
    resolver = Ar.GetResolver()

    def absolute(path: str) -> str:
        is_library_module = path.endswith(".mdl") and "/" not in path  # OmniPBR.mdl, found on Kit's search path
        if not path or "://" in path or os.path.isabs(path) or is_library_module:
            return path
        return str(resolver.Resolve(resolver.CreateIdentifier(path, anchor))) or path

    UsdUtils.ModifyAssetPaths(layer, absolute)


class PoseBaker:
    """Poses the characters of an asset root. ``fetch`` turns a URL into a local file."""

    def __init__(self, fetch: Callable[[str], str], root_url: str, out_dir: str | None = None):
        self._fetch = fetch
        self._root_url = root_url
        self._out_dir = out_dir or os.path.join(tempfile.gettempdir(), "drone_lab_people")
        self._rig: SourceRig | None = None
        self._characters: dict[str, CharacterRig] = {}

    def pose(self, character_path: str, pose: str) -> PosedCharacter:
        """The character at ``character_path`` (below the asset root) in a pose of :data:`people.POSES`."""
        return self.character(character_path).pose(self._source_rig(), POSES[pose])

    def usd(self, asset_key: str, character_path: str, pose: str) -> str:
        """The file of a posed character. It is written once and found again by its digests."""
        spec = POSES[pose]
        rig, character = self._source_rig(), self.character(character_path)
        source_digest = hashlib.sha1(f"{character.digest()}{rig.digest()}".encode()).hexdigest()[:12]
        out = os.path.join(self._out_dir, asset_key, f"{pose}-{spec.digest()}-{source_digest}.usd")
        if not os.path.isfile(out):
            metadata = {
                "asset": asset_key,
                "pose": pose,
                "pose_digest": spec.digest(),
                "source_digest": source_digest,
            }
            write_posed_usd(character.path, character.pose(rig, spec), out, metadata)
        return out

    def character(self, character_path: str) -> CharacterRig:
        if character_path not in self._characters:
            self._characters[character_path] = CharacterRig(self._fetch(f"{self._root_url}/{character_path}"))
        return self._characters[character_path]

    def _source_rig(self) -> SourceRig:
        if self._rig is None:
            clips = {p.clip for p in POSES.values()} | {layer.clip for p in POSES.values() for layer in p.layers}
            paths = {c: self._fetch(f"{self._root_url}/{ANIMATIONS_DIR}/{c}.skelanim.usd") for c in sorted(clips)}
            self._rig = SourceRig(self._fetch(f"{self._root_url}/{BIPED_RIG}"), paths)
        return self._rig


def geometry_record(posed: PosedCharacter) -> dict:
    """The entry of ``people_poses.json``. The height map is in mm, -1 where there is no body."""
    (x0, y0), grid = _underside(np.concatenate([m.points for m in posed.meshes]))
    mm = np.where(np.isnan(grid), -1, np.round(np.nan_to_num(grid) * 1000.0)).astype(int)
    return {
        "bbox_min": [round(float(v), 4) for v in posed.bbox_min],
        "bbox_max": [round(float(v), 4) for v in posed.bbox_max],
        "origin": [round(x0, 4), round(y0, 4)],
        "face": [round(float(v), 3) for v in posed.face],
        "underside_mm": mm.tolist(),
    }


def _underside(points: np.ndarray) -> tuple[tuple[float, float], np.ndarray]:
    """Lower corner of the height map, and the lowest z of the points (N, 3) in each square (NaN: none)."""
    x0 = math.floor(points[:, 0].min() / CELL) * CELL
    y0 = math.floor(points[:, 1].min() / CELL) * CELL
    ix = np.floor((points[:, 0] - x0) / CELL).astype(np.int64)
    iy = np.floor((points[:, 1] - y0) / CELL).astype(np.int64)
    grid = np.full((ix.max() + 1, iy.max() + 1), np.inf)
    np.minimum.at(grid, (ix, iy), points[:, 2])
    grid[np.isinf(grid)] = np.nan
    return (x0, y0), grid


def _triangles(mesh) -> np.ndarray:
    """Vertex indices (T, 3) of a ``UsdGeom.Mesh``."""
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    triangles, start = [], 0
    for n in np.asarray(mesh.GetFaceVertexCountsAttr().Get()):
        triangles += [(corners[start], corners[start + k], corners[start + k + 1]) for k in range(1, n - 1)]
        start += n
    return np.asarray(triangles)


def preview_sheet(baker: PoseBaker, character_path: str, out_png: str) -> str:
    """Picture of one character in every pose, each from two sides."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(baker.character(character_path).path)
    triangles = {str(p.GetPath()): _triangles(UsdGeom.Mesh(p)) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    light = np.array([0.35, -0.6, 0.72]) / np.linalg.norm([0.35, -0.6, 0.72])
    fig = plt.figure(figsize=(4.2 * len(POSES), 8.4))
    for col, pose in enumerate(POSES):
        posed = baker.pose(character_path, pose)
        body = np.concatenate([m.points[triangles[m.path]] for m in posed.meshes])
        normals = np.cross(body[:, 1] - body[:, 0], body[:, 2] - body[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        shade = 0.3 + 0.7 * np.abs(normals @ light)
        size = posed.bbox_max - posed.bbox_min
        x, y, _ = 0.5 * (posed.bbox_min + posed.bbox_max)
        r = 0.5 * float(size.max()) + 0.05
        ground = [[x - r, y - r, 0], [x + r, y - r, 0], [x + r, y + r, 0], [x - r, y + r, 0]]
        for row, (elev, azim) in enumerate(((12, -70), (8, 20))):
            ax = fig.add_subplot(2, len(POSES), row * len(POSES) + col + 1, projection="3d")
            ax.add_collection3d(Poly3DCollection([ground], facecolors=(0.55, 0.7, 0.5, 0.4)))
            skin = np.c_[shade, shade * 0.97, shade * 0.93]
            ax.add_collection3d(Poly3DCollection(body, facecolors=skin, edgecolors="none"))
            ax.set(xlim=(x - r, x + r), ylim=(y - r, y + r), zlim=(0, 2 * r))
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"{pose}\n{np.round(size, 2).tolist()} m", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=72)
    plt.close(fig)
    return out_png
