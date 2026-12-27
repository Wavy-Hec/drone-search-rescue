"""A building and a laser on the robot's back, for the Isaac Lab scene of a walking robot."""

from __future__ import annotations

import math

import numpy as np
import torch
import trimesh

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from indoor_sar.building import block_of_floors, boxes, floor_corners
from indoor_sar.people import SIZES, Body, place_people
from indoor_sar.standin import make_floor

RESOLUTION = 0.1  # cell of the floor plans [m]
WALL_HEIGHT = 1.2  # of walls and rubble: above the laser, and low enough to look into the rooms from above [m]
BUILDING_COLOUR = (0.62, 0.6, 0.56)
LASER_HEIGHT = 0.15  # above the middle of the trunk [m]
LASER_RANGE = 8.0  # [m]


def people_on_floor(seed: int, floor_size: tuple[float, float]) -> list[Body]:
    """Whom ``--people`` puts on a floor."""
    return place_people(seed, *make_floor(seed, floor_size, RESOLUTION), resolution=RESOLUTION)


def building_mesh(difficulty: float, cfg: BuildingCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """The ground, the walls and the rubble of the floors ``cfg.seeds``, and the middle of the tile. Its corner is 0, 0.

    With ``cfg.people`` also a box for everybody who lies or sits there. Isaac Lab passes a ``difficulty``, which has no
    meaning here.
    """
    grid = block_of_floors(list(cfg.seeds), cfg.columns, cfg.floor_size, RESOLUTION)
    ground = trimesh.creation.box((*cfg.size, 0.2), trimesh.transformations.translation_matrix((0, 0, -0.1)))
    ground.apply_translation((cfg.size[0] / 2, cfg.size[1] / 2, 0.0))
    meshes = [ground]
    for x0, y0, x1, y1 in boxes(grid) * RESOLUTION:
        box = trimesh.creation.box((x1 - x0, y1 - y0, WALL_HEIGHT))
        meshes.append(box.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, WALL_HEIGHT / 2)))
    if cfg.people:
        corners = floor_corners(len(cfg.seeds), cfg.columns, cfg.floor_size)
        for seed, (x, y) in zip(cfg.seeds, corners, strict=True):
            for body in people_on_floor(seed, cfg.floor_size):
                box = trimesh.creation.box(
                    SIZES[body.pose], trimesh.transformations.rotation_matrix(body.yaw, (0, 0, 1))
                )
                meshes.append(box.apply_translation((x + body.x, y + body.y, SIZES[body.pose][2] / 2)))
    return meshes, np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])


@configclass
class BuildingCfg(SubTerrainBaseCfg):
    """Floors side by side as one terrain tile. The middle of the tile is the origin of the world."""

    function = building_mesh
    seeds: tuple[int, ...] = (0,)
    columns: int = 1
    floor_size: tuple[float, float] = (24.0, 16.0)
    people: bool = False


def building_terrain(
    seeds: tuple[int, ...], columns: int = 1, floor_size: tuple[float, float] = (24.0, 16.0), people: bool = False
) -> TerrainGeneratorCfg:
    size = (columns * floor_size[0], math.ceil(len(seeds) / columns) * floor_size[1])
    building = BuildingCfg(seeds=tuple(seeds), columns=columns, floor_size=floor_size, people=people)
    return TerrainGeneratorCfg(
        size=size, num_rows=1, num_cols=1, border_width=0.0, use_cache=False, sub_terrains={"building": building}
    )


def laser(body: str, directions: int, level: bool = True) -> RayCasterCfg:
    """A 2-D laser with ``directions`` rays on a body of the robot.

    With ``level`` it does not lean with the body, as on a gimbal. The released walking policy needs that, because it
    leans the trunk 10 to 30 degrees to one side. The rays then point in fixed directions of the world, and
    :func:`scan` picks those the robot would see.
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
    """The laser as the robot sees it, ``(N, rays)`` [m], ``inf`` for a ray that met nothing.

    Ray 0 points backwards, the others follow counter-clockwise.
    """
    data, heading = env.scene["laser"].data, env.scene["robot"].data.heading_w.torch
    if env.scene["laser"].cfg.ray_alignment == "base":  # fixed to the robot
        up = torch.tensor([0.0, 0.0, LASER_HEIGHT], device=heading.device).expand(len(heading), 3)
        eye = data.pos_w.torch + quat_apply(data.quat_w.torch, up)
        ranges = (data.ray_hits_w.torch - eye.unsqueeze(1)).norm(dim=-1)
        return ranges[:, :: ranges.shape[1] // rays]
    ranges = (data.ray_hits_w.torch - data.pos_w.torch.unsqueeze(1))[..., :2].norm(dim=-1)
    directions = ranges.shape[1]
    first = (heading * directions / (2 * torch.pi)).round().long()
    turned = first.unsqueeze(1) + torch.arange(0, directions, directions // rays, device=heading.device)
    return ranges.gather(1, turned % directions)
