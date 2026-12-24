"""The drone mission's disaster site, made fit to walk on.

The site gives the terrain its ground materials by splitting the mesh into face subsets. With such subsets the mesh no
longer collides with a robot in Isaac Sim, and the robot falls through the ground. So the materials move to a copy of
the mesh that is only rendered, and the original stays as an invisible collider.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab.utils import configclass

from drone_lab.sar.scene import SarSiteCfg, spawn_sar_site

if TYPE_CHECKING:
    from pxr import Usd

logger = logging.getLogger(__name__)


@configclass
class RescueSiteCfg(SarSiteCfg):
    """The same site and the same settings, with a terrain that collides."""

    func: Callable | str = "drone_lab.tasks.rescue.site:spawn_rescue_site"


def move_ground_materials_to_visual_mesh(
    terrain_prim_path: str, visual_path: str, stage: Usd.Stage | None = None
) -> int:
    """Move the material subsets of the terrain mesh to a copy at ``visual_path`` and hide the original.

    Returns the number of subsets. Without any, no copy is made.
    """
    from pxr import Usd, UsdGeom, UsdShade

    import isaaclab.sim as sim_utils

    stage = stage if stage is not None else sim_utils.get_current_stage()
    mesh_prim = sim_utils.get_first_matching_child_prim(
        terrain_prim_path, lambda p: p.GetTypeName() == "Mesh", stage=stage
    )
    if mesh_prim is None or not mesh_prim.IsValid():
        return 0
    subsets = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(mesh_prim))
    if not subsets:
        return 0

    visual = UsdGeom.Mesh.Define(stage, visual_path)
    skip = ("physics:", "physx", "material:binding", "xformOp", "visibility")
    for attr in mesh_prim.GetAuthoredAttributes():
        name = attr.GetName()
        if name.startswith(skip) or attr.Get() is None:
            continue
        visual.GetPrim().CreateAttribute(name, attr.GetTypeName(), custom=attr.IsCustom()).Set(attr.Get())
    world = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    visual.AddTransformOp().Set(world)

    visual_binding = UsdShade.MaterialBindingAPI.Apply(visual.GetPrim())
    for subset in subsets:
        material = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding().GetMaterial()
        copy = UsdGeom.Subset.CreateGeomSubset(
            visual,
            subset.GetPrim().GetName(),
            subset.GetElementTypeAttr().Get(),
            subset.GetIndicesAttr().Get(),
            subset.GetFamilyNameAttr().Get(),
        )
        if material:
            UsdShade.MaterialBindingAPI.Apply(copy.GetPrim()).Bind(material, UsdShade.Tokens.strongerThanDescendants)
        stage.RemovePrim(subset.GetPrim().GetPath())
    visual_binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    UsdGeom.Imageable(mesh_prim).MakeInvisible()
    return len(subsets)


def spawn_rescue_site(
    prim_path: str,
    cfg: RescueSiteCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Usd.Prim:
    """Spawn the site, then move its ground materials off the collider."""
    root = spawn_sar_site(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    moved = move_ground_materials_to_visual_mesh(cfg.terrain_prim_path, f"{prim_path}/ground_visual")
    logger.info("Moved %d ground-material face subsets to a render-only copy of the terrain mesh.", moved)
    return root
