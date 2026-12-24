"""The follow camera and the ground around the site in the window and the videos."""

from __future__ import annotations

import math

import numpy as np

from drone_lab.sar.chase_view import FollowCamera, ground_below, rim_points, skirt_mesh


def test_follow_camera_frames_the_drone_and_its_scan_and_glides():
    cam = FollowCamera(offset=(-4.0, -6.0, 5.0), look_below=0.4, tau_xy=0.5, tau_z=1.0)
    eye, target = cam.update((10.0, 0.0, 7.5), ground_z=0.5, dt=0.1)
    np.testing.assert_allclose(target, [10.0, 0.0, 7.5 - 0.4 * 7.0])  # 40 % of the way down to the ground
    np.testing.assert_allclose(eye, target + [-4.0, -6.0, 5.0])
    _, target = cam.update((11.0, 0.0, 7.5), ground_z=0.5, dt=0.1)  # a 1 m jump is smoothed, not copied
    np.testing.assert_allclose(target[0], 10.0 + (1.0 - math.exp(-0.1 / 0.5)))
    _, high = FollowCamera().update((0.0, 0.0, 3.0), ground_z=None, dt=0.1)
    np.testing.assert_allclose(high, [0.0, 0.0, 3.0])  # no scan yet: look at the drone


def test_follow_camera_keeps_its_eye_above_the_site():
    cam = FollowCamera(offset=(-6.0, -8.0, 5.0), bounds=(-25.0, 25.0, -25.0, 25.0))
    eye, target = cam.update((-23.0, -18.0, 0.5), ground_z=0.05, dt=0.1)
    assert eye[0] == -25.0 and eye[1] == -25.0  # pulled in over the terrain instead of past its edge
    assert target[0] == -23.0 and target[1] == -18.0


def test_follow_camera_swings_round_to_look_back_over_the_site():
    cam = FollowCamera(offset=(-4.5, -6.5, 6.0), swing_x=(-20.0, 20.0))
    np.testing.assert_allclose(cam.eye_offset(-23.0), [-4.5, -6.5, 6.0])  # west end: looks north-east
    np.testing.assert_allclose(cam.eye_offset(23.0), [4.5, -6.5, 6.0], atol=1e-9)  # east end: looks north-west
    mid = cam.eye_offset(0.0)
    np.testing.assert_allclose(mid, [0.0, -math.hypot(4.5, 6.5), 6.0], atol=1e-9)  # same distance, due south
    xs = np.linspace(-25.0, 25.0, 501)
    angles = np.unwrap([math.atan2(*cam.eye_offset(x)[1::-1]) for x in xs])
    steps = np.diff(angles)
    assert np.all(steps >= 0.0) and steps.max() < 0.005  # one smooth turn, no jump
    eye, target = cam.update((20.0, 0.0, 7.5), ground_z=0.0, dt=0.1)
    np.testing.assert_allclose(eye - target, [4.5, -6.5, 6.0], atol=1e-9)
    assert FollowCamera().eye_offset(15.0).tolist() == [-4.5, -6.5, 6.0]  # no swing_x: the fixed offset


def test_ground_skirt_is_a_frame_around_the_site():
    points, counts, indices = skirt_mesh((-26.0, 26.0, -26.0, 26.0), 100.0, -0.01)
    assert points.shape == (8, 3) and counts == [4] * 4 and len(indices) == 16
    np.testing.assert_allclose(points[:, 2], -0.01)
    assert set(map(tuple, points[4:, :2].tolist())) == {(-26.0, -26.0), (26.0, -26.0), (26.0, 26.0), (-26.0, 26.0)}
    for q in np.reshape(indices, (4, 4)):  # every quad faces up (counter-clockwise seen from above)
        x, y = points[q, 0], points[q, 1]
        assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0.0
    rim = rim_points((-26.0, 26.0, -26.0, 26.0), inset=0.1, n=5)
    assert rim.shape == (20, 2) and np.all(np.abs(rim) <= 25.9 + 1e-9)
    assert np.all(np.isclose(np.abs(rim), 25.9).any(axis=1))  # every point lies on the inset edge


def test_ground_below_is_the_median_scan_hit():
    hits = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0], [np.inf] * 3, [0.0, 0.0, 2.0]])
    assert ground_below(hits) == 2.0 and ground_below(np.full((2, 3), np.inf)) is None
