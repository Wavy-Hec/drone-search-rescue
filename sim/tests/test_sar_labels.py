"""Segmentation ids to objects, classes and boxes."""

from __future__ import annotations

import numpy as np

from drone_lab.sar.labels import (
    class_map,
    colorize_classes,
    instance_boxes,
    object_name_from_path,
    semantic_label,
)


def _frame():
    seg = np.ones((40, 60), dtype=np.int32)  # UNLABELLED ground
    seg[0:2, 0:60] = 0  # BACKGROUND (sky)
    seg[5:15, 10:20] = 3  # the body of person_02
    seg[8:12, 20:30] = 4  # an arm of person_02, another mesh
    seg[20:30, 40:55] = 7  # a crate
    seg[30:35, 0:5] = 9  # a tree, which has no semantics
    info = {
        "idToLabels": {
            "0": "BACKGROUND",
            "1": "UNLABELLED",
            "3": "/World/sar/objects/person_02/Root/a/body",
            "4": "/World/sar/objects/person_02/Root/a/arms",
            "7": "/World/sar/objects/crate_05/Root/mesh",
            "9": "/World/sar/objects/tree_01/Root/leaves",
        },
        "idToSemantics": {
            "0": {"class": "BACKGROUND"},
            "1": {"class": "UNLABELLED"},
            "3": {"class": "person"},
            "4": {"class": "person"},
            "7": {"class": "crate"},
        },
    }
    return seg, info


def test_instance_boxes_group_meshes_by_object():
    seg, info = _frame()
    boxes = {b.name: b for b in instance_boxes(seg[..., None], info)}
    assert set(boxes) == {"person_02", "crate_05"}
    p = boxes["person_02"]
    assert p.label == "person" and p.class_id == 0 and set(p.ids) == {3, 4}
    assert p.bbox_xyxy == (10, 5, 29, 14) and p.pixels == 100 + 40
    c = boxes["crate_05"]
    assert c.label == "crate" and c.class_id == 2 and c.bbox_xyxy == (40, 20, 54, 29)


def test_object_name_from_path():
    assert object_name_from_path("/World/sar/objects/barrel_01/x") == "barrel_01"
    assert object_name_from_path("/World/envs/env_0/Robot/base_link") is None


def test_semantic_label_forms():
    assert semantic_label({"class": "person"}) == "person"
    assert semantic_label("class: cone") == "cone"
    assert semantic_label({"class": "person,forklift"}) == "person,forklift"  # two labels are a mistake: show both
    assert semantic_label(None) is None and semantic_label({}) is None
    assert semantic_label({"class": "BACKGROUND"}) is None and semantic_label({"class": "UNLABELLED"}) is None


def test_class_map_and_its_colours():
    classes = class_map(*_frame())
    assert classes[6, 12] == 0 and classes[25, 45] == 2 and classes[32, 2] == -1 and classes[0, 0] == -1
    rgb = colorize_classes(classes)
    assert rgb.shape == (40, 60, 3) and tuple(rgb[25, 45]) == (255, 225, 25)
