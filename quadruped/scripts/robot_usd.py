# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""What the scripts share about the robot's USD files: reading links and joints, and writing layers on top of them."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

PROJECT = Path(__file__).resolve().parents[1]
ASSET_DIR = PROJECT / "src" / "quadruped_lab" / "assets" / "data" / "robots" / "custom_quad"
ROBOT_USD = ASSET_DIR / "robot.usd"


def open_stage(path: Path) -> Usd.Stage:
    """Open a USD file with everything it refers to."""
    return Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)


def new_layer(comment: str, below: str) -> Sdf.Layer:
    """An unsaved text layer that adds to the file ``below`` (a path relative to where the layer will be saved)."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.comment = comment
    layer.defaultPrim = "quadruped_robot"
    layer.subLayerPaths.append(below)
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    return layer


def write_robot_variant(path: Path, comment: str, variant: str, physics_layer: str) -> None:
    """Write ``robot.usd`` plus a selected ``Physics`` variant that loads ``configuration/<physics_layer>``."""
    layer = new_layer(comment, "./robot.usd")
    robot = Sdf.PrimSpec(layer.pseudoRoot, "quadruped_robot", Sdf.SpecifierOver)
    robot.SetInfo("variantSetNames", Sdf.StringListOp.Create(prependedItems=["Physics"]))
    robot.variantSelections["Physics"] = variant
    spec = Sdf.VariantSpec(Sdf.VariantSetSpec(robot, "Physics"), variant)
    spec.primSpec.payloadList.Prepend(Sdf.Payload(f"./configuration/{physics_layer}"))
    layer.Export(str(path), args={"format": "usda"})


def composed_prims(stage: Usd.Stage) -> dict[str, tuple]:
    """``{path: (type, applied schemas, {property: value})}`` of the whole robot, with a hash in place of each array."""
    prims = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/quadruped_robot"), Usd.TraverseInstanceProxies()):
        properties = {}
        for prop in prim.GetAuthoredProperties():
            if isinstance(prop, Usd.Relationship):
                value = tuple(str(target) for target in prop.GetTargets())
            else:
                value = prop.Get()
                if type(value).__module__.startswith("pxr.Vt"):
                    value = hashlib.md5(np.asarray(value).tobytes()).hexdigest()
            properties[prop.GetName()] = value
        prims[str(prim.GetPath())] = (prim.GetTypeName(), tuple(prim.GetAppliedSchemas()), properties)
    return prims


@dataclass
class Joint:
    """A joint between two links, with its 4x4 pose in the frame of each of them."""

    name: str
    parent: str
    child: str
    in_parent: np.ndarray
    in_child: np.ndarray
    axis: str | None  # "X", "Y" or "Z", None for a fixed joint

    def child_pose(self, angle: float = 0.0) -> np.ndarray:
        """4x4 pose of the child link in the frame of the parent link, with the joint at ``angle`` [rad]."""
        turn = np.eye(4)
        if self.axis is not None:
            i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[self.axis]
            turn[i, i] = turn[j, j] = math.cos(angle)
            turn[j, i] = math.sin(angle)
            turn[i, j] = -turn[j, i]
        return self.in_parent @ turn @ np.linalg.inv(self.in_child)


class Robot:
    """Links and joints of a robot USD. ``joints`` is breadth-first from the root, the order Isaac Sim PhysX uses."""

    def __init__(self, path: Path) -> None:
        self.stage = open_stage(path)  # the prims below are only valid as long as their stage
        self._world = UsdGeom.XformCache()
        prims = self.stage.GetDefaultPrim().GetChildren()
        self.links = {prim.GetName(): prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        root = next(prim for prim in self.stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.root = root.GetName()

        unordered = [self._read_joint(prim) for prim in self.stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
        self.joints: list[Joint] = []
        queue = [self.root]
        for link in queue:  # grows while it is read
            children = [joint for joint in unordered if joint is not None and joint.parent == link]
            self.joints += children
            queue += [joint.child for joint in children]

    def _read_joint(self, prim: Usd.Prim) -> Joint | None:
        joint = UsdPhysics.Joint(prim)
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parent or not child:  # a joint to the world
            return None
        in_parent = _pose(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        in_child = _pose(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() if prim.IsA(UsdPhysics.RevoluteJoint) else None
        result = Joint(prim.GetName(), parent[0].name, child[0].name, in_parent, in_child, axis)
        drawn = self.pose_in_link(self.links[result.child], result.parent)
        error = np.abs(result.child_pose()[:3, 3] - drawn[:3, 3]).max()
        if error > 1e-4:
            raise ValueError(f"joint {result.name}: its frames and the drawn links differ by {error:.2e} m")
        return result

    def pose_in_link(self, prim: Usd.Prim, link: str) -> np.ndarray:
        """4x4 pose of a prim in the frame of a link, as drawn in the file."""
        link_pose = np.array(self._world.GetLocalToWorldTransform(self.links[link])).T  # USD multiplies row vectors
        return np.linalg.inv(link_pose) @ np.array(self._world.GetLocalToWorldTransform(prim)).T

    def link_poses(self, joint_pos: dict[str, float]) -> dict[str, np.ndarray]:
        """4x4 pose of every link in the root link's frame. ``joint_pos`` [rad] has regular expressions as keys."""
        poses = {self.root: np.eye(4)}
        for joint in self.joints:
            angle = next((value for key, value in joint_pos.items() if re.fullmatch(key, joint.name)), 0.0)
            poses[joint.child] = poses[joint.parent] @ joint.child_pose(angle)
        return poses


def _pose(position: Gf.Vec3f, rotation: Gf.Quatf) -> np.ndarray:
    matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(rotation)).SetTranslateOnly(Gf.Vec3d(position))
    return np.array(matrix).T
