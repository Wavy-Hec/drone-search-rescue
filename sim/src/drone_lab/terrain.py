"""The survey area: a random 40 m x 40 m terrain from Isaac Lab's terrain generator, the same on every machine.

Some of Isaac Lab's sub-terrains draw from numpy's global random state. The ones used here are seeded per tile, so
the simulator and the scripts that run on the CPU get exactly the same mesh.
"""

from __future__ import annotations

import zlib
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfTerrainBaseCfg,
    HfWaveTerrainCfg,
    hf_terrains,
)
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.trimesh import MeshPyramidStairsTerrainCfg
from isaaclab.utils import configclass

from .paths import Area

if TYPE_CHECKING:
    import trimesh

    from isaaclab.terrains import SubTerrainBaseCfg


def tile_seed(cfg: SubTerrainBaseCfg, difficulty: float) -> int:
    """32-bit seed of one tile, from the seed of the terrain and the difficulty and type of the tile."""
    name = zlib.crc32(type(cfg).__name__.encode())
    return (int(cfg.seed or 0) * 1_000_003 + int(round(float(difficulty) * 1e6)) * 7919 + name) % (2**32)


def seeded_random_uniform_terrain(
    difficulty: float, cfg: HfRandomUniformTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Isaac Lab's ``random_uniform_terrain`` with a seed per tile; leaves numpy's global random state as it was."""
    state = np.random.get_state()
    np.random.seed(tile_seed(cfg, difficulty))
    try:
        return hf_terrains.random_uniform_terrain(difficulty, cfg)
    finally:
        np.random.set_state(state)


@configclass
class SeededHfRandomUniformTerrainCfg(HfRandomUniformTerrainCfg):
    function: str = "drone_lab.terrain:seeded_random_uniform_terrain"


@height_field_to_mesh
def stepped_blocks_terrain(difficulty: float, cfg: SteppedBlocksTerrainCfg) -> tuple[np.ndarray, np.ndarray]:
    """Rectangular blocks at random places. Where blocks overlap, the highest one counts."""
    rng = np.random.default_rng(tile_seed(cfg, difficulty))
    cell = cfg.horizontal_scale
    nx, ny = int(cfg.size[0] / cell), int(cfg.size[1] / cell)
    heights = np.zeros((nx, ny))
    tallest = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    levels = np.arange(cfg.height_step, tallest + 1e-9, cfg.height_step)
    for _ in range(cfg.num_blocks):
        width = max(2, int(rng.uniform(*cfg.block_size_range) / cell))
        length = max(2, int(rng.uniform(*cfg.block_size_range) / cell))
        x0 = int(rng.integers(0, max(1, nx - width)))
        y0 = int(rng.integers(0, max(1, ny - length)))
        block = heights[x0 : x0 + width, y0 : y0 + length]
        np.maximum(block, rng.choice(levels), out=block)
    origin = np.array([0.5 * (nx - 1) * cell, 0.5 * (ny - 1) * cell, 0.0])
    return np.rint(heights / cfg.vertical_scale).astype(np.int16), origin


@configclass
class SteppedBlocksTerrainCfg(HfTerrainBaseCfg):
    function: str = "drone_lab.terrain:stepped_blocks_terrain"

    block_size_range: tuple[float, float] = (1.0, 3.0)  # edge length [m]
    height_range: tuple[float, float] = MISSING  # tallest block at difficulty 0 and 1 [m]
    height_step: float = 0.5  # block heights are multiples of this [m]
    num_blocks: int = 12  # per tile


# 4 x 4 tiles of 10 m inside a flat border, heights from about -2 m to 3 m.
# Do not add MeshRandomGridTerrainCfg: it draws from torch's CUDA generator, so the mesh would depend on the GPU.
SURVEY_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=17,
    curriculum=False,
    size=(10.0, 10.0),
    border_width=6.0,
    border_height=1.0,
    num_rows=4,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    # Isaac Lab's slope correction (0.75) moves vertices at steep tile edges and leaves slits that rays fall
    # through, about 1 % of the area. Without it, walls are ramps 0.1 m wide.
    slope_threshold=None,
    difficulty_range=(0.4, 1.0),
    color_scheme="height",
    use_cache=False,
    sub_terrains={
        "hills": SeededHfRandomUniformTerrainCfg(
            proportion=0.22, noise_range=(0.0, 3.0), noise_step=0.05, downsampled_scale=2.0
        ),
        "rough": SeededHfRandomUniformTerrainCfg(
            proportion=0.10, noise_range=(0.0, 0.4), noise_step=0.05, downsampled_scale=0.5
        ),
        "pyramid": HfPyramidSlopedTerrainCfg(proportion=0.16, slope_range=(0.4, 0.7), platform_width=1.5),
        "pit": HfInvertedPyramidSlopedTerrainCfg(proportion=0.08, slope_range=(0.3, 0.45), platform_width=1.5),
        "waves": HfWaveTerrainCfg(proportion=0.10, amplitude_range=(0.6, 1.5), num_waves=2),
        "blocks": SteppedBlocksTerrainCfg(proportion=0.20, height_range=(1.5, 3.0), num_blocks=12),
        "stairs": MeshPyramidStairsTerrainCfg(
            proportion=0.14, step_height_range=(0.25, 0.5), step_width=0.8, platform_width=1.5, border_width=0.25
        ),
    },
)


def terrain_area(cfg: TerrainGeneratorCfg) -> Area:
    """The area of the tiles, without the border. The generator puts its centre at the world origin."""
    half_x = 0.5 * cfg.size[0] * cfg.num_rows
    half_y = 0.5 * cfg.size[1] * cfg.num_cols
    return Area(-half_x, half_x, -half_y, half_y)


def terrain_height_range(vertices: np.ndarray, area: Area, spacing: float) -> tuple[float, float]:
    """Lowest and highest terrain under a survey of ``area``, whose turns reach half a ``spacing`` outside it."""
    z = vertices[area.inset(-0.5 * spacing - 0.5).contains(vertices), 2]
    return float(z.min()), float(z.max())


def generate_terrain_mesh(cfg: TerrainGeneratorCfg = SURVEY_TERRAIN_CFG) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices (V, 3), faces (F, 3))`` in the world frame, the mesh the simulator imports for the same config."""
    from isaaclab.terrains import TerrainGenerator
    from isaaclab.utils import clone

    mesh = TerrainGenerator(clone(cfg), device="cpu").terrain_mesh
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
