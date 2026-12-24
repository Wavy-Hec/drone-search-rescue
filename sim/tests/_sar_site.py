"""Sites for the tests of ``drone_lab.sar``. Generating one takes a moment, so each is generated once."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from drone_lab.sar.scenario import Scenario, ScenarioCfg, TerrainSite, generate_scenario


@cache
def terrain_site() -> TerrainSite:
    pytest.importorskip("isaaclab")
    return TerrainSite()


@cache
def sar_scenario(seed: int, style: str = "natural") -> Scenario:
    return generate_scenario(ScenarioCfg(seed=seed, people_style=style), site=terrain_site())


def check_spacing(scenario: Scenario) -> None:
    """Every two objects keep their distance, trees aside."""
    objects = scenario.labeled()
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            same_group = a.group is not None and a.group == b.group
            gap = scenario.cfg.cluster_gap if same_group else scenario.cfg.gap
            if "pad_cones" in (a.group, b.group):
                gap = 0.0
            distance = math.dist(a.center[:2], b.center[:2])
            assert distance >= a.radius + b.radius + gap - 1e-6, (a.name, b.name, distance)


def check_inside_area(scenario: Scenario, obj) -> None:
    x0, x1, y0, y1 = scenario.area
    footprint = np.asarray(obj.footprint_xy)
    margin = scenario.cfg.area_margin - 1e-6
    assert footprint[:, 0].min() >= x0 + margin and footprint[:, 0].max() <= x1 - margin, obj.name
    assert footprint[:, 1].min() >= y0 + margin and footprint[:, 1].max() <= y1 - margin, obj.name
