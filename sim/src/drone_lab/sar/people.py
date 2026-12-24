"""The natural poses of the people: how each is made, and its measured shape on every character.

A pose is one frame of an animation clip with a few joints turned (:mod:`drone_lab.sar.pose_baking` makes the mesh). The
shapes are in ``people_poses.json``, so a site can be generated without the assets. After a change of the poses, run:

    python -m drone_lab.sar.people --write-data [--preview runs/people_poses]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

PEOPLE_STYLES = ("tpose", "natural")  # the characters as shipped, or in the poses below
DATA_FILE = Path(__file__).with_name("people_poses.json")
DATA_FORMAT = "drone_lab.sar.people_poses/v2"
CELL = 0.05  # size of a square in the height maps [m]
MIRROR_SUFFIX = "_mirrored"

Axis = tuple[float, float, float]
X: Axis = (1.0, 0.0, 0.0)  # to the left of a standing character, which faces -Y
Y: Axis = (0.0, 1.0, 0.0)
Z: Axis = (0.0, 0.0, 1.0)

# Joints whose skin carries a sitting body.
SEAT = ("Hip", "Pelvis", "L_ThighTwist01", "R_ThighTwist01", "L_ThighTwist02", "R_ThighTwist02")


def mirror_joint(joint: str) -> str:
    """The joint on the other side of the body: ``L_Hand`` for ``R_Hand``, ``Head`` for ``Head``."""
    side = {"L_": "R_", "R_": "L_"}.get(joint[:2])
    return side + joint[2:] if side else joint


def _mirror_axis(axis: Axis) -> Axis:
    """Rotation axis after swapping left and right (x -> -x)."""
    return (axis[0], -axis[1], -axis[2])


@dataclass(frozen=True)
class Turn:
    """Rotate a joint and everything below it about a body axis."""

    joint: str
    axis: Axis
    degrees: float

    def mirrored(self) -> Turn:
        return Turn(mirror_joint(self.joint), _mirror_axis(self.axis), self.degrees)


@dataclass(frozen=True)
class Ground:
    """Rotate a joint until the part below ``measure`` touches the ground, whatever the character's proportions."""

    joint: str
    axis: Axis
    limits: tuple[float, float]  # of the angle [deg]
    measure: str
    reference: tuple[str, ...] = ()  # joints that define the ground; empty: everything the joint does not move
    offset: float = 0.0  # height above the ground to stop at [m]

    def mirrored(self) -> Ground:
        return replace(
            self,
            joint=mirror_joint(self.joint),
            axis=_mirror_axis(self.axis),
            measure=mirror_joint(self.measure),
            reference=tuple(mirror_joint(r) for r in self.reference),
        )


@dataclass(frozen=True)
class Layer:
    """Joints taken from another clip."""

    clip: str
    frame: float
    joints: tuple[str, ...]


@dataclass(frozen=True)
class PoseSpec:
    """One natural pose. A change of any field, even the description, changes the digest."""

    key: str
    role: str  # "victim" or "responder"
    tag: str  # what the person does; the variants of a pose share it
    clip: str
    frame: float
    layers: tuple[Layer, ...] = ()
    edits: tuple[Turn | Ground, ...] = ()
    lay: tuple[tuple[Axis, float], ...] = ()  # rotations [deg] that lay the body down, in order
    mirror: bool = False  # swap left and right of the clip
    description: str = ""

    def mirrored(self) -> PoseSpec:
        """The pose with left and right swapped. The character itself is not mirrored, so lettering stays readable."""
        return replace(
            self,
            key=f"{self.key}{MIRROR_SUFFIX}",
            edits=tuple(e.mirrored() for e in self.edits),
            lay=tuple((_mirror_axis(axis), degrees) for axis, degrees in self.lay),
            mirror=not self.mirror,
            description=f"{self.description} (mirrored)",
        )

    def digest(self) -> str:
        """Short hash of the definition. It marks the data file and the baked meshes."""
        blob = json.dumps({"type": "PoseSpec", **asdict(self)}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]


_BASE_POSES = (
    PoseSpec(
        "lying_back",
        "victim",
        "lying",
        "stand_idle_loop",
        0,
        edits=(
            Turn("Head", Z, 28.0),
            Ground("NeckTwist01", X, (-35.0, 15.0), "Head"),
            Ground("R_Thigh", X, (-10.0, 20.0), "R_Foot"),
            Turn("L_Thigh", X, -18.0),
            Ground("L_Calf", X, (0.0, 60.0), "L_Foot"),
            Turn("L_Upperarm", Y, -10.0),
            Turn("R_Upperarm", Y, 14.0),
            Ground("L_Upperarm", X, (-10.0, 40.0), "L_Forearm"),
            Ground("R_Upperarm", X, (-10.0, 40.0), "R_Forearm"),
        ),
        lay=((X, -90.0),),
        description="on the back, arms by the sides, one knee bent, head turned",
    ),
    PoseSpec(
        "lying_side",
        "victim",
        "on side",
        "stand_idle_loop",
        0,
        edits=(
            Turn("R_Upperarm", X, -85.0),
            Turn("R_Forearm", X, -30.0),
            Turn("L_Upperarm", X, -75.0),
            Turn("L_Forearm", X, -40.0),
            Ground("L_Upperarm", Z, (-80.0, 10.0), "L_Hand"),
            Turn("L_Thigh", X, -70.0),
            Turn("L_Calf", X, 85.0),
            Ground("L_Thigh", Z, (-60.0, 10.0), "L_Calf"),
            Turn("R_Thigh", X, -15.0),
            Turn("R_Calf", X, 20.0),
            Ground("R_Thigh", Y, (-10.0, 25.0), "R_Calf"),
            Ground("NeckTwist01", Y, (-40.0, 5.0), "Head", offset=0.04),
        ),
        lay=((X, -90.0), (Y, -90.0)),
        description="recovery position on the right side: top knee and hand on the ground, face forward",
    ),
    PoseSpec(
        "sitting",
        "victim",
        "sitting",
        "Sit",
        30,
        edits=(
            Turn("R_Calf", X, -80.0),
            Ground("R_Thigh", X, (-25.0, 20.0), "R_Calf", SEAT, 0.01),
            Turn("L_Thigh", X, -35.0),
            Ground("L_Calf", X, (-70.0, 40.0), "L_Foot", SEAT, 0.0),
            Turn("L_Upperarm", X, -28.0),
        ),
        description="sitting on the ground, one leg out, the other knee up",
    ),
    PoseSpec(
        "standing_waving",
        "victim",
        "waving",
        "stand_idle_wave_loop",
        36,
        description="waving one arm above the head",
    ),
    PoseSpec(
        "standing_waving_wide",
        "victim",
        "waving",
        "stand_idle_wave_loop",
        54,
        description="waving one arm out to the side",
    ),
    PoseSpec(
        "standing_looking",
        "responder",
        "looking",
        "stand_idle_loop",
        0,
        layers=(Layer("LookAround", 108, ("Neck1", "Neck2", "Head")),),
        edits=(
            Turn("L_Upperarm", Y, -7.0),
            Turn("R_Upperarm", Y, 6.0),
            Turn("L_Forearm", X, -22.0),
            Turn("R_Forearm", X, -12.0),
            Turn("R_Thigh", X, -9.0),
            Turn("R_Calf", X, 18.0),
            Ground("R_Foot", X, (-25.0, 10.0), "R_ToeBase", ("L_Foot", "L_ToeBase")),
        ),
        description="standing at ease, one knee relaxed, looking up and to the side",
    ),
    PoseSpec(
        "standing_pointing",
        "responder",
        "pointing",
        "push_button",
        36,
        description="pointing ahead",
    ),
    PoseSpec(
        "walking",
        "responder",
        "walking",
        "stand_walk_loop",
        8,
        description="walking, mid-stride",
    ),
)

POSES: dict[str, PoseSpec] = {p.key: p for base in _BASE_POSES for p in (base, base.mirrored())}

VICTIM_POSES = tuple(k for k, p in POSES.items() if p.role == "victim")
RESPONDER_POSES = tuple(k for k, p in POSES.items() if p.role == "responder")
VICTIM_TAGS = tuple(dict.fromkeys(POSES[k].tag for k in VICTIM_POSES))
RESPONDER_TAGS = tuple(dict.fromkeys(POSES[k].tag for k in RESPONDER_POSES))


def variants(tag: str) -> tuple[str, ...]:
    """The poses that show the same thing: mirror images, sometimes another frame of the clip."""
    return tuple(k for k, p in POSES.items() if p.tag == tag)


@dataclass(frozen=True)
class PoseGeometry:
    """Shape of one character in one pose [m], with z up and the origin at the bottom centre of the box.

    Standing and sitting people face -Y, lying people have their head towards +Y.
    """

    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    origin: tuple[float, float]  # lower corner (x, y) of the height map
    face: tuple[float, float, float]  # unit vector the face looks along
    underside: np.ndarray = field(repr=False)  # (nx, ny) lowest point of the body above each square, NaN where empty

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(float(b - a) for a, b in zip(self.bbox_min, self.bbox_max, strict=True))


@lru_cache(maxsize=1)
def _load_data() -> dict:
    data = json.loads(DATA_FILE.read_text())
    if data["format"] != DATA_FORMAT or data["cell_m"] != CELL:
        raise ValueError(f"{DATA_FILE} is out of date: run python -m drone_lab.sar.people --write-data")
    return data


@lru_cache(maxsize=256)
def pose_geometry(asset_key: str, pose: str) -> PoseGeometry:
    """Shape of a character (a key of ``assets.ASSETS``) in a pose of :data:`POSES`. KeyError for anything else."""
    record = _load_data()["people"][asset_key][pose]
    mm = np.asarray(record["underside_mm"], dtype=np.float64)
    underside = np.where(mm < 0, np.nan, mm / 1000.0)
    underside.setflags(write=False)
    return PoseGeometry(
        bbox_min=tuple(record["bbox_min"]),
        bbox_max=tuple(record["bbox_max"]),
        origin=tuple(record["origin"]),
        face=tuple(record["face"]),
        underside=underside,
    )


def data_digests() -> dict[str, str]:
    """Digests of the poses that ``people_poses.json`` was made with."""
    return dict(_load_data()["poses"])


def _write_data(records: dict[str, dict[str, dict]]) -> None:
    """Write ``people_poses.json`` with one line per character and pose, to keep its diffs readable."""

    def block(items, indent: str) -> str:
        return ",\n".join(f'{indent}"{key}": {text}' for key, text in items)

    people = []
    for key, poses in sorted(records.items()):
        lines = block(((pose, json.dumps(r, separators=(",", ":"))) for pose, r in sorted(poses.items())), "   ")
        people.append((key, f"{{\n{lines}\n  }}"))
    fields = [
        ("format", json.dumps(DATA_FORMAT)),
        ("cell_m", json.dumps(CELL)),
        ("poses", json.dumps({k: p.digest() for k, p in POSES.items()})),
        ("people", f"{{\n{block(people, '  ')}\n }}"),
    ]
    DATA_FILE.write_text(f"{{\n{block(fields, ' ')}\n}}\n")


def main(argv: list[str] | None = None) -> None:
    from isaaclab.utils.assets import retrieve_file_path

    from .asset_cache import asset_cache_dir
    from .assets import asset_root, assets_of
    from .pose_baking import PoseBaker, geometry_record, preview_sheet

    parser = argparse.ArgumentParser(description="Bake the natural poses and write people_poses.json.")
    parser.add_argument("--write-data", action="store_true", help=f"rewrite {DATA_FILE.name}")
    parser.add_argument("--preview", type=str, default=None, help="folder for a picture of every character")
    parser.add_argument("--people", nargs="*", default=None, help="asset keys (default: every person)")
    args = parser.parse_args(argv)
    if args.write_data and args.people is not None:
        parser.error("--write-data needs every person (drop --people)")
    cache = asset_cache_dir()
    baker = PoseBaker(lambda url: retrieve_file_path(url, download_dir=cache), asset_root())
    records: dict[str, dict[str, dict]] = {}
    for spec in assets_of("person"):
        if args.people is not None and spec.key not in args.people:
            continue
        records[spec.key] = {pose: geometry_record(baker.pose(spec.path, pose)) for pose in POSES}
        sizes = {
            pose: [round(b - a, 2) for a, b in zip(r["bbox_min"], r["bbox_max"], strict=True)]
            for pose, r in records[spec.key].items()
        }
        print(f"{spec.key}: {sizes}", flush=True)
        if args.preview:
            print(preview_sheet(baker, spec.path, os.path.join(args.preview, f"{spec.key}.png")), flush=True)
    if args.write_data:
        _write_data(records)
        print(DATA_FILE)


if __name__ == "__main__":
    main()
