"""The survey terrain from Isaac Lab's terrain generator, on the CPU."""

from __future__ import annotations

import numpy as np
import pytest

from drone_lab.mapping import MeshHeightQuery

pytest.importorskip("isaaclab")
pytest.importorskip("trimesh")

from drone_lab import terrain  # noqa: E402


def test_terrain_is_deterministic_and_independent_of_global_rng():
    np.random.seed(1)
    v1, f1 = terrain.generate_terrain_mesh()
    np.random.seed(2)
    state = np.random.get_state()
    v2, f2 = terrain.generate_terrain_mesh()
    assert np.array_equal(v1, v2) and np.array_equal(f1, f2)
    assert np.array_equal(state[1], np.random.get_state()[1])


def test_terrain_size_heights_and_no_gaps():
    vertices, faces = terrain.generate_terrain_mesh()
    area = terrain.terrain_area(terrain.SURVEY_TERRAIN_CFG)
    assert (area.width, area.height) == (40.0, 40.0)
    edge = 20 + terrain.SURVEY_TERRAIN_CFG.border_width
    assert np.allclose(vertices[:, :2].min(axis=0), -edge) and np.allclose(vertices[:, :2].max(axis=0), edge)
    z = vertices[area.contains(vertices), 2]
    assert 2.0 < z.max() < 4.5 and -3.0 < z.min() < 0.0
    points = np.random.default_rng(0).uniform(-edge + 0.01, edge - 0.01, (100_000, 2))
    assert not np.isnan(MeshHeightQuery(vertices, faces)(points)).any()  # no ray falls through


def test_tile_seed_and_blocks_terrain():
    cfg = terrain.SteppedBlocksTerrainCfg(height_range=(1.0, 2.0), size=(10.0, 10.0))
    cfg.seed = 5
    assert terrain.tile_seed(cfg, 0.5) == terrain.tile_seed(cfg, 0.5) != terrain.tile_seed(cfg, 0.6)
    meshes, origin = terrain.stepped_blocks_terrain(1.0, cfg)
    highest = max(m.vertices[:, 2].max() for m in meshes)
    assert 0.5 <= highest <= 2.0 + 1e-6 and origin.shape == (3,)
