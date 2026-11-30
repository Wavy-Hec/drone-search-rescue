"""Strict success rule of the rescue finale: arrival, falls after it, the hold, the distance to the real person;
how close a walk came to the site's objects; and how the robot stopped next to the person, against hand-computed
numbers.

numpy only (runs in env_isaaclab with ``python tests/test_teaming_outcome.py`` or under pytest).
"""

from __future__ import annotations

import math

from _runner import main_for

R = 2.5
L, W = 0.89, 0.47
"""The custom quadruped's footprint [m]."""
PERSON = [[-0.8, -0.25], [0.8, -0.25], [0.8, 0.25], [-0.8, 0.25]]
"""A lying person's outline: 1.6 m x 0.5 m around the origin, along x [m]."""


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


def test_outline_distance():
    import numpy as np

    from drone_lab.teaming.outcome import outline_distance

    points = [[0.0, 0.0], [0.5, 0.1], [0.0, -1.25], [2.0, 0.0], [1.1, 0.65]]
    d = outline_distance(points, PERSON)
    # inside (0, twice), 1 m below the long side, 1.2 m off the short side, (0.3, 0.4) m off the corner (0.8, 0.25)
    assert d.shape == (5,) and np.allclose(d, [0.0, 0.0, 1.0, 1.2, 0.5])
    assert outline_distance([0.0, -1.25], PERSON).shape == (1,)


def test_body_rectangle():
    import numpy as np

    from drone_lab.teaming.outcome import body_rectangle

    # heading +x: front right, front left, rear left, rear right
    corners = body_rectangle([1.0, 2.0], 0.0, L, W)
    expected = [[1.445, 1.765], [1.445, 2.235], [0.555, 2.235], [0.555, 1.765]]
    assert corners.shape == (4, 2) and np.allclose(corners, expected)
    # heading +y: the length along y, the front right corner on the +x side
    corners = body_rectangle([1.0, 2.0], math.pi / 2, L, W)
    assert np.allclose(corners, [[1.235, 2.445], [0.765, 2.445], [0.765, 1.555], [1.235, 1.555]])
    x, y = corners[:, 0], corners[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    assert abs(area - L * W) < 1e-12  # counter-clockwise


def test_body_gap():
    from drone_lab.teaming.outcome import body_gap

    s45 = math.sqrt(0.5)
    # facing the person from 1.25 m below its centre: the front edge at y = -0.805, 0.555 m below the outline
    assert abs(body_gap([0.0, -1.25], math.pi / 2, PERSON, L, W) - 0.555) < 1e-9
    # sideways there: the long side at y = -1.015
    assert abs(body_gap([0.0, -1.25], 0.0, PERSON, L, W) - 0.765) < 1e-9
    # heading away from the corner (0.8, 0.25) along the diagonal, 0.5 m out in x and y: the rear edge is L / 2
    # behind the centre, whose distance to the corner is 0.5 * sqrt(2) (an outline corner against a body edge)
    gap = body_gap([1.3, 0.75], math.pi / 4, PERSON, L, W)
    assert abs(gap - (0.5 * math.sqrt(2.0) - L / 2)) < 1e-9
    # turned 45 deg, 1.5 m right of the centre: the rear left corner, (L / 2 + W / 2) sqrt(1/2) behind the centre in
    # x, is nearest the short side x = 0.8 (a body corner against an outline edge)
    gap = body_gap([1.5, 0.0], math.pi / 4, PERSON, L, W)
    assert abs(gap - (1.5 - 0.8 - (L / 2 + W / 2) * s45)) < 1e-9
    # across the person, every corner of either outside the other: the edges cross
    assert body_gap([0.0, 0.0], math.pi / 2, [[-2.0, -0.05], [2.0, -0.05], [2.0, 0.05], [-2.0, 0.05]], L, W) == 0.0
    # one inside the other, either way
    assert body_gap([0.0, 0.0], 0.0, [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]], L, W) == 0.0
    assert body_gap([0.0, 0.0], 0.3, [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]], L, W) == 0.0
    # front edge on the outline
    assert abs(body_gap([0.0, -0.695], math.pi / 2, PERSON, L, W)) < 1e-9


def _boundary(polygon, step=0.001):
    """Points every ``step`` [m] or closer along a closed outline."""
    import numpy as np

    a = np.asarray(polygon, dtype=float)
    b = np.roll(a, -1, axis=0)
    pieces = []
    for p, q in zip(a, b, strict=True):
        n = max(2, int(math.ceil(float(np.linalg.norm(q - p)) / step)) + 1)
        pieces.append(p + np.linspace(0.0, 1.0, n)[:, None] * (q - p))
    return np.concatenate(pieces)


def test_body_gap_against_a_dense_sampling():
    import numpy as np

    from drone_lab.teaming.outcome import approach_walk_metrics, body_gap, body_rectangle, outline_distance

    rng = np.random.default_rng(7)
    overlaps = 0
    for _ in range(150):
        # a star-shaped outline (not convex in general) and a body up to 2 m from its centre, heading anywhere
        angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, 7))
        radii = rng.uniform(0.3, 1.2, 7)
        outline = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        xy, yaw = rng.uniform(-2.0, 2.0, 2), float(rng.uniform(-math.pi, math.pi))
        body = body_rectangle(xy, yaw, L, W)
        # sampled, each boundary against the other polygon: at most half a step above the true gap
        sampled = min(
            float(outline_distance(_boundary(body), outline).min()),
            float(outline_distance(_boundary(outline), body).min()),
        )
        gap = body_gap(xy, yaw, outline, L, W)
        assert -1e-9 <= sampled - gap <= 6e-4, (sampled, gap)
        overlaps += gap == 0.0
    assert 20 <= overlaps <= 130  # both kinds of case came up
    # the closest body of a walk is the closest of all its rows
    r, phi = rng.uniform(1.5, 3.0, 400), rng.uniform(0.0, 2.0 * math.pi, 400)
    xy = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    yaw = rng.uniform(-math.pi, math.pi, 400)
    still = np.zeros(400)
    m = approach_walk_metrics(np.arange(400.0), xy, yaw, still, still, still, None, None, PERSON, [0.0, 0.0])
    assert m["body_gap_min_m"] == round(min(body_gap(p, a, PERSON, L, W) for p, a in zip(xy, yaw, strict=True)), 3)


def test_facing_error_deg():
    from drone_lab.teaming.outcome import facing_error_deg

    assert abs(facing_error_deg([0.0, -2.0], math.pi / 2, [0.0, 0.0])) < 1e-9
    assert abs(facing_error_deg([0.0, -2.0], 0.0, [0.0, 0.0]) - 90.0) < 1e-9
    assert abs(facing_error_deg([0.0, -2.0], -math.pi / 2, [0.0, 0.0]) - 180.0) < 1e-9
    # across +-180 deg: the bearing is -179 deg, the heading +179 deg
    assert abs(facing_error_deg([1.0, 0.0], math.radians(179.0), [0.0, -math.tan(math.radians(1.0))]) - 2.0) < 1e-9
    # several turns of heading
    assert abs(facing_error_deg([0.0, -2.0], math.pi / 2 + 4 * math.pi + math.radians(10.0), [0.0, 0.0]) - 10.0) < 1e-9
    assert math.isnan(facing_error_deg([1.0, 1.0], 0.3, [1.0, 1.0]))


def _approach_walk():
    """A walk to the lying person of :data:`PERSON`, every 0.25 s, with the hand-computed numbers of its end.

    Rows 0-19 (t 0-4.75 s): up x = 0 from y = -6 to -1.25 at 1 m/s, heading +y; on 20 deg ground in rows 4-7 with
    yaw-rate commands 0.2, -0.5, 0.3, 0.1 rad/s; 0.9 rad/s in row 10 on 16.9 deg ground (not steep); 1.3 m/s in
    row 12. It arrives in row 19, 1.0 m from the outline. Rows 20-27 (t 5-6.75 s), the hold: it creeps up to
    y = -1.2 at 0.025 m/s and turns left to 95 deg. Row 28 (t 7 s), after the hold: back at the start.
    """
    import numpy as np

    t = 0.25 * np.arange(29)
    y = np.concatenate([np.linspace(-6.0, -1.25, 20), -1.25 + 0.05 * np.arange(1, 9) / 8, [-6.0]])
    xy = np.column_stack([np.zeros(29), y])
    yaw = np.radians(np.concatenate([np.full(20, 90.0), 90.0 + 5.0 * np.arange(1, 9) / 8, [90.0]]))
    speed = np.concatenate([np.full(20, 1.0), np.full(8, 0.025), [0.0]])
    speed[12] = 1.3
    slope = np.zeros(29)
    slope[4:8] = 20.0
    slope[10] = 16.9
    wz = np.zeros(29)
    wz[4:8] = [0.2, -0.5, 0.3, 0.1]
    wz[10] = 0.9
    return t, xy, yaw, speed, wz, slope


def test_approach_walk_metrics_on_a_synthetic_walk():
    from drone_lab.teaming.outcome import approach_walk_metrics

    t, xy, yaw, speed, wz, slope = _approach_walk()
    m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.75, 6.75, PERSON, [0.0, 0.0], L, W)
    assert list(m) == [
        "stand_off_m",
        "closing_m",
        "body_gap_min_m",
        "facing_error_deg",
        "hold_drift_m",
        "top_speed_mps",
        "steep_yaw_rate_max",
    ]
    # the end of the hold, row 27: 1.2 - 0.25 m from the outline, 0.05 m closer than at the arrival, 0.05 m from it
    assert (m["stand_off_m"], m["closing_m"], m["hold_drift_m"]) == (0.95, 0.05, 0.05)
    # heading 95 deg against the bearing of 90 deg to the centre
    assert m["facing_error_deg"] == 5.0
    # closest body, also in row 27: the front right corner sits sin(95) L / 2 - cos(95) W / 2 = 0.46379 m ahead of
    # the centre in y, at x = 0.195 m (in front of the long side), so 0.95 - 0.46379 m from it
    s, c = math.sin(math.radians(95.0)), math.cos(math.radians(95.0))
    assert abs(m["body_gap_min_m"] - (0.95 - (s * L / 2 - c * W / 2))) < 5e-4
    # the lurch of row 12; the -0.5 rad/s on 20 deg ground, not the 0.9 rad/s on 16.9 deg
    assert (m["top_speed_mps"], m["steep_yaw_rate_max"]) == (1.3, 0.5)
    # the defaults are the custom quadruped's footprint
    assert approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.75, 6.75, PERSON, [0.0, 0.0]) == m
    # an arrival between two rows counts from the next row; the hold's end from the row before it
    assert approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.7, 6.8, PERSON, [0.0, 0.0]) == m


def test_approach_walk_metrics_edges():
    import numpy as np

    from drone_lab.teaming.outcome import approach_walk_metrics

    t, xy, yaw, speed, wz, slope = _approach_walk()
    arrival_keys = ("stand_off_m", "closing_m", "facing_error_deg", "hold_drift_m")
    # no arrival: only what the whole walk tells
    for arrival in (None, math.nan, 7.5):
        m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, arrival, None, PERSON, [0.0, 0.0])
        assert all(m[k] is None for k in arrival_keys)
        assert (m["top_speed_mps"], m["steep_yaw_rate_max"]) == (1.3, 0.5) and m["body_gap_min_m"] is not None
    # without the end of the hold, the last row ends it: back at the start, 5.75 m out, 4.75 m further than at the
    # arrival, and facing the person again
    m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.75, None, PERSON, [0.0, 0.0])
    assert (m["stand_off_m"], m["closing_m"], m["hold_drift_m"], m["facing_error_deg"]) == (5.75, -4.75, 4.75, 0.0)
    # an end of the hold before the arrival is the arrival's row
    m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.75, 1.0, PERSON, [0.0, 0.0])
    assert (m["stand_off_m"], m["closing_m"], m["hold_drift_m"], m["facing_error_deg"]) == (1.0, 0.0, 0.0, 0.0)
    # no outline: the distances to it stay unknown
    m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.75, 6.75, None, [0.0, 0.0])
    assert m["stand_off_m"] is None and m["closing_m"] is None and m["body_gap_min_m"] is None
    assert (m["facing_error_deg"], m["hold_drift_m"]) == (5.0, 0.05)
    # never on steep ground; tumbling into the person after arriving
    m = approach_walk_metrics(t, xy, yaw, speed, wz, np.zeros(29), 4.75, 6.75, PERSON, [0.0, 0.0])
    assert m["steep_yaw_rate_max"] == 0.0
    fell = xy.copy()
    fell[24] = [0.3, -0.5]
    m = approach_walk_metrics(t, fell, yaw, speed, wz, slope, 4.75, 6.75, PERSON, [0.0, 0.0])
    assert m["body_gap_min_m"] == 0.0 and m["stand_off_m"] == 0.95
    # no rows at all
    m = approach_walk_metrics([], np.zeros((0, 2)), [], [], [], [], None, None, PERSON, [0.0, 0.0])
    assert all(v is None for v in m.values()) and len(m) == 7


def test_approach_walk_metrics_leave_out_unknown_rows():
    """Rows with an unknown time, position, heading, speed or yaw-rate command (NaN) count for none of the measures
    that need them. Added to the synthetic walk (one just after the arrival time, one just before the end of the
    hold, two closer to the person, two with nothing known but steep ground), they change nothing; with every row
    unknown every measure is None. No value is ever NaN."""
    import json

    import numpy as np

    from drone_lab.teaming.outcome import approach_walk_metrics

    t, xy, yaw, speed, wz, slope = _approach_walk()
    m = approach_walk_metrics(t, xy, yaw, speed, wz, slope, 4.7, 6.8, PERSON, [0.0, 0.0])
    nan = math.nan
    rows = [list(row) for row in zip(t, xy[:, 0], xy[:, 1], np.degrees(yaw), speed, wz, slope, strict=True)]
    unknown = {  # before row k: t [s], x, y [m], yaw [deg], speed [m/s], yaw-rate command [rad/s], slope [deg]
        5: (1.1, nan, nan, nan, nan, nan, 20.0),  # nothing known, on steep ground
        13: (3.05, 0.0, -3.0, 90.0, nan, nan, 20.0),  # where it was, but not how fast or how it was turned
        19: (4.72, 0.0, nan, 90.0, 0.5, 0.0, 0.0),  # after the arrival time, before the arrival's row: no position
        26: (nan, 0.0, -0.6, 90.0, 0.0, 0.0, 0.0),  # in the hold, 0.6 m closer to the person: no time
        27: (6.7, 0.0, -0.6, nan, 0.0, 0.0, 0.0),  # the same with no heading
        28: (6.78, nan, nan, 95.0, 0.0, 0.0, 0.0),  # after the hold's last row, before its end: no position
    }
    for k in sorted(unknown, reverse=True):
        rows.insert(k, list(unknown[k]))
    rows = np.array(rows)
    walk = (rows[:, 0], rows[:, 1:3], np.radians(rows[:, 3]), rows[:, 4], rows[:, 5], rows[:, 6])
    assert len(rows) == 35 and np.isnan(rows).any(axis=1).sum() == 6
    got = approach_walk_metrics(*walk, 4.7, 6.8, PERSON, [0.0, 0.0])
    assert got == m and "NaN" not in json.dumps(got), (got, m)
    # every row unknown: nothing to measure
    blank = np.full(29, nan)
    m = approach_walk_metrics(t, np.full((29, 2), nan), blank, blank, blank, slope, 4.75, 6.75, PERSON, [0.0, 0.0])
    assert all(v is None for v in m.values()) and len(m) == 7
    # only the speeds unknown: the top speed is, the rest is measured
    m = approach_walk_metrics(t, xy, yaw, blank, wz, slope, 4.75, 6.75, PERSON, [0.0, 0.0])
    assert m["top_speed_mps"] is None and m["steep_yaw_rate_max"] == 0.5 and m["stand_off_m"] == 0.95


if __name__ == "__main__":
    main_for(globals(), "test_teaming_outcome")
