"""The reference trajectories of the tracking task."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from drone_lab.reference import SHAPES, ReferenceBank  # noqa: E402


def _fixed(shape: str, size: float = 2.0, z_amp: float = 0.0) -> ReferenceBank:
    """One trajectory with a peak speed of 1 m/s."""
    bank = ReferenceBank(1)
    bank.sample(torch.arange(1), fixed_shape=shape, fixed_size=size, fixed_speed=1.0, fixed_z_amp=z_amp)
    return bank


def test_speed_bound_and_analytic_velocity():
    torch.manual_seed(3)
    bank = ReferenceBank(512)
    bank.sample(torch.arange(512))
    t = torch.linspace(0.0, 40.0, 2001)
    dt = float(t[1] - t[0])
    for e in range(0, 512, 37):
        ids = torch.full((len(t),), e)
        p, v = bank.position(t, ids), bank.velocity(t, ids)
        assert float(v.norm(dim=1).max()) <= float(bank.speed[e]) * (1 + 1e-4)
        v_num = (p[2:] - p[:-2]) / (2 * dt)
        assert float((v_num - v[1:-1]).abs().max()) < 2e-3
        assert float(p[:, :2].abs().max()) <= float(bank.size[e]) * 1.01 + 1e-6


@pytest.mark.parametrize("shape", SHAPES)
def test_fixed_shapes_are_deterministic(shape):
    t = torch.linspace(0.0, 10.0, 101)
    ids = torch.zeros(len(t), dtype=torch.long)
    torch.manual_seed(1)
    a = _fixed(shape)
    torch.manual_seed(2)
    b = _fixed(shape)
    assert torch.allclose(a.position(t, ids), b.position(t, ids))


def test_circle_and_figure8_geometry():
    t = torch.linspace(0.0, 2 * math.pi * 2.0 / 1.0, 400)
    ids = torch.zeros(len(t), dtype=torch.long)
    circle = _fixed("circle")
    r = circle.position(t, ids)[:, :2].norm(dim=1)
    assert torch.allclose(r, torch.full_like(r, 2.0), atol=1e-4)
    assert torch.allclose(circle.velocity(t, ids).norm(dim=1), torch.ones(len(t)), atol=1e-4)
    p = _fixed("figure8").position(t, ids)
    assert abs(float(p[:, 0].max()) - 2.0) < 0.01 and abs(float(p[:, 1].max()) - 1.0) < 0.01


def test_vertical_wave_stays_within_the_speed_budget():
    bank = _fixed("circle", size=1.5, z_amp=0.3)
    z = bank.position(torch.linspace(0, 60, 600), torch.zeros(600, dtype=torch.long))[:, 2]
    assert 0.0 < float(z.max()) <= 0.3 + 1e-6
