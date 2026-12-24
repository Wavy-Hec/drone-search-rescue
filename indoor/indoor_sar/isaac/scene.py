"""What the indoor tasks add to a walking robot's Isaac Lab scene: a building, and a laser on the robot's back."""

from __future__ import annotations

import numpy as np
import torch
import trimesh
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from indoor_sar.building import block_of_floors, boxes

RESOLUTION = 0.1
"""Cell of the floor plans [m]."""

WALL_HEIGHT = 1.2
"""Walls and rubble [m]: above the laser, and low enough to look into the rooms from above."""

LASER_HEIGHT = 0.15
"""The laser sits this far above the middle of the trunk [m]."""

LASER_RANGE = 8.0
"""[m]"""


def building_mesh(difficulty: float, cfg: BuildingCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """The floors of ``cfg.seeds`` as one mesh, with its corner at 0, 0 (``difficulty`` is Isaac Lab's; not used)."""
    grid = block_of_floors(list(cfg.seeds), cfg.columns, cfg.floor_size, RESOLUTION)
    ground = trimesh.creation.box((*cfg.size, 0.2), trimesh.transformations.translation_matrix((0, 0, -0.1)))
    ground.apply_translation((cfg.size[0] / 2, cfg.size[1] / 2, 0.0))
    meshes = [ground]
    for x0, y0, x1, y1 in boxes(grid) * RESOLUTION:
        box = trimesh.creation.box((x1 - x0, y1 - y0, WALL_HEIGHT))
        meshes.append(box.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, WALL_HEIGHT / 2)))
    return meshes, np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])


@configclass
class BuildingCfg(SubTerrainBaseCfg):
    """Stand-in floors side by side as one terrain tile. The middle of the tile is the origin of the world."""

    function = building_mesh
    seeds: tuple[int, ...] = (0,)
    columns: int = 1
    floor_size: tuple[float, float] = (24.0, 16.0)


def building_terrain(
    seeds: tuple[int, ...], columns: int = 1, floor_size: tuple[float, float] = (24.0, 16.0)
) -> TerrainGeneratorCfg:
    """Terrain for a scene: the floors ``seeds``, ``columns`` of them side by side."""
    size = (columns * floor_size[0], -(-len(seeds) // columns) * floor_size[1])
    building = BuildingCfg(seeds=tuple(seeds), columns=columns, floor_size=floor_size)
    return TerrainGeneratorCfg(
        size=size, num_rows=1, num_cols=1, border_width=0.0, use_cache=False, sub_terrains={"building": building}
    )


def laser(body: str, directions: int, level: bool = True) -> RayCasterCfg:
    """A 2-D laser on a body of the robot, with ``directions`` rays.

    ``level``: it stays level, as on a gimbal. Its rays then point in fixed directions of the world, and :func:`scan`
    picks those the robot would see. The released walking policy needs that: it leans the trunk 10 to 30 degrees to one
    side. Otherwise the laser is fixed to the body and leans with it.
    """
    return RayCasterCfg(
        prim_path=body,
        mesh_prim_paths=["/World/ground"],
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, LASER_HEIGHT)),
        ray_alignment="world" if level else "base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=360.0 / directions,
        ),
        max_distance=LASER_RANGE,
    )


def scan(env, rays: int) -> torch.Tensor:
    """The laser as the robot sees it, ``(N, rays)`` [m]: ray 0 points backwards, the others follow counter-clockwise.
    ``inf`` for a ray that met nothing."""
    data, heading = env.scene["laser"].data, env.scene["robot"].data.heading_w.torch
    if env.scene["laser"].cfg.ray_alignment == "base":  # fixed to the robot: its rays are the robot's
        up = torch.tensor([0.0, 0.0, LASER_HEIGHT], device=heading.device).expand(len(heading), 3)
        eye = data.pos_w.torch + quat_apply(data.quat_w.torch, up)
        ranges = (data.ray_hits_w.torch - eye.unsqueeze(1)).norm(dim=-1)
        return ranges[:, :: ranges.shape[1] // rays]
    ranges = (data.ray_hits_w.torch - data.pos_w.torch.unsqueeze(1))[..., :2].norm(dim=-1)
    directions = ranges.shape[1]
    first = (heading * directions / (2 * torch.pi)).round().long()
    turned = first.unsqueeze(1) + torch.arange(0, directions, directions // rays, device=heading.device)
    return ranges.gather(1, turned % directions)
