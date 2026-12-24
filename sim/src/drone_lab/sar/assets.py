"""The USD files and ground materials of the disaster site: where they are, how big they are, what class they get.

Sizes were measured in the Isaac Sim 6.2 asset bucket on 2026-11-01, from the mesh points in the rest pose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ASSET_ROOT_6_2 = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"

CLASSES: tuple[str, ...] = ("person", "vehicle", "crate", "barrel", "pallet", "cone", "landing_pad")
CLASS_IDS: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}  # the detector uses the same order
UNLABELED = "tree"  # spawned without a semantic label: trees only hide things
SEMANTIC_TYPE = "class"  # the labels read "class: person"


def asset_root() -> str:
    """``ISAACSIM_ASSET_ROOT`` if set (Isaac Lab reads it too), else the 6.2 bucket."""
    root = os.environ.get("ISAACSIM_ASSET_ROOT", "").rstrip("/\\")
    return root or ASSET_ROOT_6_2


@dataclass(frozen=True)
class AssetSpec:
    """One USD file. The box is in metres (unit fix applied), in the asset's own frame with z up."""

    key: str
    category: str  # a class, or UNLABELED
    path: str  # below the asset root
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    meters_per_unit: float = 1.0  # 0.01 for the files made in centimetres
    scale_range: tuple[float, float] = (1.0, 1.0)  # size multiplier, drawn per object
    weight: float = 1.0  # how often it is picked within its category

    @property
    def url(self) -> str:
        return f"{asset_root()}/{self.path}"

    @property
    def size(self) -> tuple[float, float, float]:
        """Size (dx, dy, dz) before the size multiplier [m]."""
        return tuple(float(b - a) for a, b in zip(self.bbox_min, self.bbox_max, strict=True))


# The characters stand in a T-pose, facing -Y, with the origin between their feet.
_PEOPLE = [
    ("male_construction_05", "male_adult_construction_05_new", (-0.920, -0.225, 0.0), (0.919, 0.195, 1.773)),
    ("female_business_02", "F_Business_02", (-0.781, -0.192, 0.0), (0.781, 0.157, 1.607)),
    ("female_police_01", "female_adult_police_01_new", (-0.841, -0.212, 0.0), (0.841, 0.165, 1.687)),
    ("female_medical_01", "F_Medical_01", (-0.812, -0.221, 0.0), (0.813, 0.198, 1.680)),
    ("male_medical_01", "M_Medical_01", (-0.936, -0.244, 0.0), (0.936, 0.175, 1.788)),
    ("female_police_02", "female_adult_police_02", (-0.830, -0.204, 0.0), (0.830, 0.167, 1.688)),
    ("female_police_03", "female_adult_police_03_new", (-0.834, -0.212, 0.0), (0.834, 0.193, 1.671)),
    ("male_construction_01", "male_adult_construction_01_new", (-0.899, -0.223, 0.0), (0.898, 0.179, 1.797)),
    ("male_construction_03", "male_adult_construction_03", (-0.876, -0.209, 0.0), (0.876, 0.193, 1.781)),
    ("male_police_04", "male_adult_police_04", (-0.904, -0.232, 0.0), (0.904, 0.197, 1.771)),
]
_PROPS = "Isaac/Environments/Simple_Warehouse/Props"

ASSETS: dict[str, AssetSpec] = {
    a.key: a
    for a in [
        *(
            AssetSpec(key, "person", f"Isaac/People/Characters/{name}/{name}.usd", lo, hi, scale_range=(0.96, 1.04))
            for key, name, lo, hi in _PEOPLE
        ),
        AssetSpec(
            "forklift", "vehicle", "Isaac/Props/Forklift/forklift.usd", (-0.607, -1.747, -0.002), (0.607, 1.747, 2.153)
        ),
        AssetSpec("card_box_a", "crate", f"{_PROPS}/SM_CardBoxA_01.usd", (-0.35, -0.25, 0.0), (0.35, 0.25, 0.5)),
        AssetSpec("card_box_b", "crate", f"{_PROPS}/SM_CardBoxB_01.usd", (-0.25, -0.25, 0.0), (0.25, 0.25, 0.5)),
        AssetSpec(
            "plastic_crate_a",
            "crate",
            f"{_PROPS}/SM_CratePlastic_A_01.usd",
            (-0.308, -0.24, 0.0),
            (0.308, 0.259, 0.435),
        ),
        AssetSpec(
            "plastic_crate_c",
            "crate",
            f"{_PROPS}/SM_CratePlastic_C_01.usd",
            (-0.252, -0.346, 0.0),
            (0.252, 0.421, 0.338),
        ),
        AssetSpec(
            "wood_crate",
            "crate",
            "NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Shipping/Wood_Crates/Plywood_B/"
            "PlywoodCrate_B02_100x100x100cm_PR_NV_01.usd",
            (-0.501, -0.504, 0.0),
            (0.501, 0.504, 1.017),
            meters_per_unit=0.01,
            weight=1.5,
        ),
        AssetSpec(
            "barrel_a",
            "barrel",
            f"{_PROPS}/SM_BarelPlastic_A_01.usd",
            (-0.3, -0.354, 0.0),
            (0.3, 0.354, 0.901),
            weight=2.0,
        ),
        AssetSpec("barrel_b", "barrel", f"{_PROPS}/SM_BarelPlastic_B_01.usd", (-0.3, -0.354, 0.0), (0.3, 0.354, 0.588)),
        AssetSpec("pallet", "pallet", "Isaac/Props/Pallet/pallet.usd", (-0.605, -0.4, 0.0), (0.608, 0.402, 0.143)),
        AssetSpec(
            "pallet_warehouse", "pallet", f"{_PROPS}/SM_PaletteA_01.usd", (-0.605, -0.5, 0.0), (0.608, 0.503, 0.211)
        ),
        AssetSpec(
            "traffic_cone",
            "cone",
            f"{_PROPS}/S_TrafficCone.usd",
            (-0.168, -0.167, 0.0),
            (0.168, 0.167, 0.463),
            scale_range=(1.5, 1.5),  # a small warehouse cone: make it as tall as a road cone (0.69 m)
        ),
        # The boxes of the trees include the foliage. They are scaled down to stay well below the drone.
        AssetSpec(
            "douglas_fir",
            UNLABELED,
            "NVIDIA/Assets/Vegetation/Trees/Douglas_Fir.usd",
            (-1.393, -1.366, 0.0),
            (1.630, 1.405, 6.026),
            meters_per_unit=0.01,
            scale_range=(0.7, 0.9),
        ),
        AssetSpec(
            "red_ash",
            UNLABELED,
            "NVIDIA/Assets/Vegetation/Trees/Red_Ash.usd",
            (-3.053, -2.918, 0.0),
            (2.680, 3.138, 8.435),
            meters_per_unit=0.01,
            scale_range=(0.55, 0.65),
        ),
        AssetSpec(
            "scarlet_oak",
            UNLABELED,
            "NVIDIA/Assets/Vegetation/Trees/Scarlet_Oak.usd",
            (-4.902, -5.431, -0.344),
            (5.507, 4.826, 12.409),
            meters_per_unit=0.01,
            scale_range=(0.38, 0.45),
        ),
        AssetSpec(
            "white_pine",
            UNLABELED,
            "NVIDIA/Assets/Vegetation/Trees/White_Pine.usd",
            (-1.008, -1.038, -0.351),
            (0.992, 1.085, 1.999),
            meters_per_unit=0.01,
            scale_range=(1.2, 1.5),
        ),
    ]
}


def assets_of(category: str) -> list[AssetSpec]:
    return [a for a in ASSETS.values() if a.category == category]


@dataclass(frozen=True)
class GroundMaterial:
    """An OmniPBR material whose texture is projected onto the terrain in world space."""

    key: str
    path: str
    texture_scale: float  # 0.4: the texture repeats every 2.5 m
    albedo_brightness: float | None = None  # darkens materials that are too bright in the sun, None keeps them

    @property
    def url(self) -> str:
        return f"{asset_root()}/{self.path}"


GROUND_MATERIALS: dict[str, GroundMaterial] = {
    m.key: m
    for m in [
        GroundMaterial("grass", "NVIDIA/Materials/Base/Natural/Grass_Countryside.mdl", 0.4),
        GroundMaterial("soil", "NVIDIA/Materials/Base/Natural/Soil_Rocky.mdl", 0.4, 0.8),
        GroundMaterial("gravel", "NVIDIA/Materials/Base/Stone/Gravel.mdl", 0.5, 0.6),
        GroundMaterial("concrete", "NVIDIA/Materials/Base/Masonry/Concrete_Rough.mdl", 0.4, 0.45),
        GroundMaterial("asphalt", "NVIDIA/Materials/Base/Natural/Asphalt.mdl", 0.5, 0.7),
    ]
}

SKY_HDRI = "Isaac/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
