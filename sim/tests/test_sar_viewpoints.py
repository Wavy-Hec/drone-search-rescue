"""Where the preview of a site puts the drone and the close-up camera."""

from __future__ import annotations

import math

import pytest

from drone_lab.sar.scenario import ScenarioCfg, TerrainSite, generate_scenario
from drone_lab.sar.topdown import person_tag
from drone_lab.sar.viewpoints import closeups, drone_targets


@pytest.fixture(scope="module")
def site() -> TerrainSite:
    pytest.importorskip("isaaclab")
    pytest.importorskip("trimesh")
    return TerrainSite()


def test_closeups_show_every_pose_from_a_few_metres(site):
    scenario = generate_scenario(ScenarioCfg(seed=0), site=site)
    views = closeups(scenario, site)
    tags = [tag for tag, *_ in views]
    assert set(tags) == {person_tag(o).replace(" ", "_") for o in scenario.by_category("person")}
    assert len(tags) == len(set(tags))
    for _, person, eye, target in views:
        assert 2.8 < math.dist(eye, target) < 4.0
        assert eye[2] > site.height(eye[0], eye[1])
        assert math.dist(target[:2], person.center[:2]) < 1e-9
    assert [person.name for _, person, *_ in closeups(scenario, site, ["person_01"])] == ["person_01"]


@pytest.mark.parametrize("style", ["natural", "tpose"])
def test_drone_targets_are_different_objects(site, style):
    scenario = generate_scenario(ScenarioCfg(seed=0, people_style=style), site=site)
    targets = drone_targets(scenario)
    assert [tag for tag, *_ in targets[:3]] == ["landing_pad", "survey_start", "landing_pad_yaw90"]
    names = [obj.name for _, obj, *_ in targets[3:]]
    assert len(names) >= 5 and len(names) == len(set(names))
