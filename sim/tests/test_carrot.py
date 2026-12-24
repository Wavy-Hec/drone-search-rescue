"""The carrot: speed, lead limit, clamping, the reference it gives, and following it along a survey path."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drone_lab.carrot import advance_carrot, clamp_offset, interpolate_path, pad_paths, path_reference  # noqa: E402
from drone_lab.paths import Area, lawnmower  # noqa: E402

DIAGONAL = np.array([[0.0, 0.0, 5.0], [30.0, 40.0, 5.0]])  # 50 m, direction (0.6, 0.8, 0)
CLIMB = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])  # 10 m straight up, padded to the length of the diagonal


def test_interpolate_straight_and_padded():
    short = np.array([[0.0, 0.0, 5.0], [2.0, 0.0, 5.0]])
    long = np.array([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 4.0, 5.0]])
    pts, arc, length = pad_paths([short, long], 0.25)
    assert pts.shape[0] == 2 and torch.allclose(length, torch.tensor([2.0, 14.0]))
    p, _ = interpolate_path(pts, arc, torch.tensor([1.0, 12.0]))
    assert torch.allclose(p, torch.tensor([[1.0, 0.0, 5.0], [10.0, 2.0, 5.0]]), atol=1e-5)
    # beyond the end, and in the padding, it stays on the last point
    p, _ = interpolate_path(pts, arc, torch.tensor([50.0, 50.0]))
    assert torch.allclose(p, torch.tensor([[2.0, 0.0, 5.0], [10.0, 4.0, 5.0]]), atol=1e-5)
    p, _ = interpolate_path(pts, arc, torch.tensor([-1.0, -1.0]))
    assert torch.allclose(p[:, :2], torch.zeros(2, 2), atol=1e-6)


def test_carrot_moves_at_speed_when_drone_keeps_up():
    pts, arc, _ = pad_paths([np.array([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]])], 0.25)
    s = torch.zeros(1)
    for _ in range(20):
        carrot, _ = interpolate_path(pts, arc, s)
        drone = carrot - torch.tensor([[0.3, 0.0, 0.0]])  # closer than slow_lead
        s, _, gate = advance_carrot(s, pts, arc, drone, 1.5, 0.1, 1.0, 0.7)
        assert torch.allclose(gate, torch.ones(1))
    assert torch.allclose(s, torch.tensor([3.0]), atol=1e-4)


def test_carrot_never_runs_away_from_a_stuck_drone():
    pts, arc, _ = pad_paths([lawnmower(Area(-10, 10, -10, 10), 4.0, 6.0)], 0.25)
    drone = pts[:, 0].clone()
    s = torch.zeros(1)
    for _ in range(500):
        s, carrot, gate = advance_carrot(s, pts, arc, drone, 2.0, 0.1, 1.0, 0.7)
        assert torch.linalg.norm(carrot - drone) <= 1.0 + 1e-5
    assert float(s) <= 1.0 + 1e-5 and float(gate) < 1e-3


@pytest.mark.parametrize("speed, max_lead", [(6.0, 1.0), (10.0, 1.0), (2.0, 0.5)])
def test_carrot_keeps_moving_at_high_commanded_speed(speed, max_lead):
    """At these speeds a full step would overshoot ``max_lead``. If such steps were rejected, the carrot would stall."""
    pts, arc, length = pad_paths([lawnmower(Area(-20, 20, -20, 20), 4.0, 7.5)], 0.25)
    s = torch.zeros(1)
    drone = pts[:, 0].clone()
    dt = 0.1
    for step in range(300):
        s_old = s.clone()
        s, carrot, _ = advance_carrot(s, pts, arc, drone, speed, dt, max_lead, 0.7 * max_lead)
        assert step < 30 or float(s - s_old) >= 1e-6, f"the carrot waited in step {step}"
        assert float(torch.linalg.norm(carrot - drone)) <= max_lead + 1e-5
        # like the trained policy: it closes the offset in about 0.75 s and flies 1.33 m/s at most (measured)
        v = (carrot - drone) / 0.75
        drone = drone + v * torch.clamp(1.33 / torch.linalg.norm(v).clamp(min=1e-9), max=1.0) * dt
    assert float(s) < float(length[0]) - 1.0  # not at the end yet, so every step could have moved
    # the drone flies at its top speed, or as fast as max_lead lets it
    assert float(s) > 0.9 * min(1.33, max_lead / 0.75) * 30.0


def test_clamp_offset_ball_and_box():
    off = torch.tensor([[3.0, 4.0, 0.0], [0.3, -0.4, 0.2], [0.0, 0.0, 0.0], [0.9, 0.9, 0.9]])
    out = clamp_offset(off, 1.0, (1.0, 1.0, 1.0))
    assert torch.allclose(out[0], torch.tensor([0.6, 0.8, 0.0]), atol=1e-6)  # same direction, norm 1
    assert torch.allclose(out[1], off[1]) and torch.allclose(out[2], off[2])
    assert torch.allclose(torch.linalg.norm(out[3]), torch.tensor(1.0), atol=1e-6)
    box = clamp_offset(torch.tensor([[2.0, -0.2, -3.0]]), None, (0.5, 0.5, 1.0))
    assert torch.allclose(box, torch.tensor([[0.5, -0.2, -1.0]]))


def test_follower_stays_in_training_box_and_completes():
    paths = [lawnmower(Area(-10, 10, -10, 0), 4.0, 6.0), lawnmower(Area(-10, 10, 0, 10), 4.0, 6.0)]
    pts, arc, length = pad_paths(paths, 0.25)
    pos = pts[:, 0].clone().double()
    vel = torch.zeros_like(pos)
    s = torch.zeros(2)
    dt, worst = 0.1, 0.0
    for _ in range(3000):
        s, carrot, _ = advance_carrot(s, pts, arc, pos.float(), 1.2, dt, 1.0, 0.7)
        acc = 2.0 * (carrot.double() - pos) - 2.5 * vel  # sluggish, so it lags well behind
        vel = vel + acc * dt
        pos = pos + vel * dt
        obs = clamp_offset((pos - carrot.double()).float(), 1.0, (1.0, 1.0, 1.0))
        worst = max(worst, float(torch.linalg.norm(pos.float() - carrot, dim=-1).max()))
        assert torch.all(obs.abs() <= 1.0 + 1e-6)
        if torch.all(s >= length - 1e-4):
            break
    assert torch.all(s >= length - 1e-4), (s, length)
    assert worst <= 1.0 + 0.05


def test_reference_on_straight_paths_is_speed_times_direction():
    pts, arc, _ = pad_paths([DIAGONAL, CLIMB], 0.25)
    # 1.5 m/s along the diagonal and 1 m/s up the climb
    vel, ahead = path_reference(pts, arc, torch.tensor([10.0, 2.0]), torch.tensor([10.15, 2.1]), 0.1, (0.5, 1.0))
    assert vel.shape == (2, 3) and ahead.shape == (2, 2, 3)
    assert torch.allclose(vel, torch.tensor([[0.9, 1.2, 0.0], [0.0, 0.0, 1.0]]), atol=1e-3)
    # arclengths 10.9 m and 11.65 m on the diagonal, 2.6 m and 3.1 m on the climb
    expected = torch.tensor([[[6.54, 8.72, 5.0], [6.99, 9.32, 5.0]], [[0.0, 0.0, 2.6], [0.0, 0.0, 3.1]]])
    assert torch.allclose(ahead, expected, atol=1e-3)


def test_reference_follows_the_path_round_a_corner():
    corner = np.array([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 10.0, 5.0]])
    pts, arc, _ = pad_paths([corner], 0.25)
    # 0.1 m along x, then 0.1 m along y, in 0.1 s
    vel, ahead = path_reference(pts, arc, torch.tensor([9.9]), torch.tensor([10.1]), 0.1, (0.5, 1.0))
    assert torch.allclose(vel, torch.tensor([[1.0, 1.0, 0.0]]), atol=1e-3)  # displacement / dt, not speed x tangent
    # 1 m and 2 m further along the path
    assert torch.allclose(ahead, torch.tensor([[[10.0, 1.1, 5.0], [10.0, 2.1, 5.0]]]), atol=1e-3)


def test_lookahead_stops_at_the_end_of_the_path():
    pts, arc, _ = pad_paths([DIAGONAL, CLIMB], 0.25)
    # Both are 0.4 m before the end. On the diagonal (2 m/s) both points lie past it, on the climb (0.5 m/s) only the
    # second one.
    vel, ahead = path_reference(pts, arc, torch.tensor([49.4, 9.55]), torch.tensor([49.6, 9.6]), 0.1, (0.5, 1.0))
    assert torch.allclose(vel, torch.tensor([[1.2, 1.6, 0.0], [0.0, 0.0, 0.5]]), atol=1e-3)
    expected = torch.tensor([[[30.0, 40.0, 5.0], [30.0, 40.0, 5.0]], [[0.0, 0.0, 9.85], [0.0, 0.0, 10.0]]])
    assert torch.allclose(ahead, expected, atol=1e-3)


def test_lookahead_sits_on_a_waiting_carrot():
    pts, arc, _ = pad_paths([DIAGONAL, CLIMB], 0.25)
    s = torch.tensor([20.0, 4.0])
    vel, ahead = path_reference(pts, arc, s, s, 0.1, (0.5, 1.0))
    assert torch.equal(vel, torch.zeros(2, 3))
    carrot = torch.tensor([[12.0, 16.0, 5.0], [0.0, 0.0, 4.0]])
    assert torch.allclose(ahead[:, 0], carrot, atol=1e-4) and torch.allclose(ahead[:, 1], carrot, atol=1e-4)
