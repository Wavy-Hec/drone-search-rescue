"""Strict success rule of the rescue finale: arrival, falls after it, the hold, the distance to the real person;
and how close a walk came to the site's objects.

numpy only (runs in env_isaaclab with ``python tests/test_teaming_outcome.py`` or under pytest).
"""

from __future__ import annotations

import math

from _runner import main_for

R = 2.5


def test_clean_walk_is_a_strict_success():
    from drone_lab.teaming.outcome import strict_success

    assert strict_success(24.3, [], True, 1.4, R) == (True, "")


def test_never_arrived():
    from drone_lab.teaming.outcome import NOT_ARRIVED, strict_success

    assert strict_success(None, [], False, 0.5, R) == (False, NOT_ARRIVED)
    assert strict_success(math.nan, [3.0], False, 0.5, R) == (False, NOT_ARRIVED)


def test_fall_before_arrival_is_allowed_fall_after_is_not():
    from drone_lab.teaming.outcome import FELL_AFTER_ARRIVAL, strict_success

    # fell on the way, respawned and arrived: the rule only cares about what happens after arriving
    assert strict_success(30.0, [12.0, 20.5], True, 1.0, R) == (True, "")
    # tipped over 0.1 s after arriving, respawned, held the rest of the time: still not a rescue
    assert strict_success(30.0, [12.0, 30.1], True, 1.0, R) == (False, FELL_AFTER_ARRIVAL)
    # a fall in the very step of the arrival counts as after it
    assert strict_success(30.0, [30.0], True, 1.0, R) == (False, FELL_AFTER_ARRIVAL)


def test_hold_must_complete():
    from drone_lab.teaming.outcome import HOLD_NOT_COMPLETED, strict_success

    assert strict_success(30.0, [], False, 1.0, R) == (False, HOLD_NOT_COMPLETED)


def test_distance_to_the_real_person():
    from drone_lab.teaming.outcome import NO_DISTANCE, TOO_FAR, strict_success

    assert strict_success(30.0, [], True, R, R) == (True, "")  # on the radius counts
    assert strict_success(30.0, [], True, R + 1e-3, R) == (False, TOO_FAR)
    assert strict_success(30.0, [], True, None, R) == (False, NO_DISTANCE)
    assert strict_success(30.0, [], True, math.nan, R) == (False, NO_DISTANCE)


def test_first_failing_condition_is_reported():
    from drone_lab.teaming.outcome import FELL_AFTER_ARRIVAL, strict_success

    # fell after arriving, ran out of retries (no hold) and ended far away: the fall is named
    assert strict_success(30.0, [31.0], False, 9.0, R) == (False, FELL_AFTER_ARRIVAL)


def test_falls_after():
    from drone_lab.teaming.outcome import falls_after

    assert falls_after(None, [1.0, 2.0]) == 0
    assert falls_after(math.nan, [1.0]) == 0
    assert falls_after(10.0, [5.0, 10.0, 11.0]) == 2


def _objects():
    """Ground-truth records: a 1 m crate, a tree (canopy footprint 3 m wide, trunk at its origin) and the pad."""
    return [
        {
            "name": "crate_00",
            "category": "crate",
            "footprint_xy": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "position": [0.5, 0.5, 0],
        },
        {
            "name": "tree_00",
            "category": "tree",
            "footprint_xy": [[3.5, -1.5], [6.5, -1.5], [6.5, 1.5], [3.5, 1.5]],
            "position": [5.0, 0.0, 0.0],
        },
        {
            "name": "landing_pad_00",
            "category": "landing_pad",
            "footprint_xy": [[-9, -9], [-7, -9], [-7, -7]],
            "position": [-8, -8, 0],
        },
    ]


def test_object_outlines_and_closest_approach():
    import numpy as np

    from drone_lab.teaming.outcome import (
        CONTACT_DISTANCE_M,
        TREE_TRUNK_RADIUS_M,
        closest_approach,
        contacts,
        object_outlines,
    )

    outlines = object_outlines(_objects())
    assert [name for name, _ in outlines] == ["crate_00", "tree_00"]  # the pad is walked on
    trunk = outlines[1][1]
    assert np.allclose(np.hypot(trunk[:, 0] - 5.0, trunk[:, 1]), TREE_TRUNK_RADIUS_M)
    # a walk along y = -0.6 under the tree's crown, 0.4 m from its trunk and 0.6 m from the crate
    walk = np.column_stack([np.linspace(-2.0, 8.0, 101), np.full(101, -0.6)])
    name, d = closest_approach(walk, outlines)
    assert name == "tree_00" and abs(d - (0.6 - TREE_TRUNK_RADIUS_M)) < 0.01
    assert contacts(walk, outlines, CONTACT_DISTANCE_M) == []
    assert contacts(walk, outlines, 0.5) == ["tree_00"] and contacts(walk, outlines, 0.61) == ["crate_00", "tree_00"]
    # straight through the crate: inside its outline counts as 0
    through = np.column_stack([np.linspace(-1.0, 2.0, 31), np.full(31, 0.5)])
    assert closest_approach(through, outlines) == ("crate_00", 0.0)
    assert contacts(through, outlines, CONTACT_DISTANCE_M) == ["crate_00"]
    assert (
        closest_approach(np.zeros((0, 2)), outlines) == (None, math.inf)
        and contacts(np.zeros((0, 2)), outlines, 1.0) == []
    )
    assert closest_approach(walk, []) == (None, math.inf)


if __name__ == "__main__":
    main_for(globals(), "test_teaming_outcome")
