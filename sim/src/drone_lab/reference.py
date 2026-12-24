"""Smooth reference trajectories for the tracking task, one per environment.

Each axis is a sum of two sinusoids around an offset, ``p(t) = offset + sum(amp * sin(freq * t + phase))``. That covers
circles, figure-eights, Lissajous curves and smooth random curves, and the velocity is exact.
"""

from __future__ import annotations

import math

import torch

NUM_WAVES = 2  # sinusoids per axis

Waves = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # amp [m], freq [rad/s] and phase [rad] of the sinusoids


def _one_wave_per_axis(x: Waves, y: Waves) -> Waves:
    """Horizontal waves ``(n, 2, NUM_WAVES)`` with one sinusoid ``(n,)`` for x and one for y."""
    waves = torch.zeros(3, len(x[0]), 2, NUM_WAVES, device=x[0].device)
    for i in range(3):
        waves[i, :, 0, 0], waves[i, :, 1, 0] = x[i], y[i]
    return waves[0], waves[1], waves[2]


# Each shape turns its size [m], peak speed [m/s], phase [rad] and direction of travel (1 or -1), all (n,), into
# horizontal waves. With ``fixed`` nothing about it is random.


def _circle(size, speed, phase, direction, fixed) -> Waves:
    w = speed / size
    return _one_wave_per_axis((size, w, phase + math.pi / 2), (size * direction, w, phase))


def _figure8(size, speed, phase, direction, fixed) -> Waves:
    """Gerono's lemniscate; its peak speed is ``size * w * sqrt(2)``."""
    w = speed / (size * math.sqrt(2.0))
    return _one_wave_per_axis((size, w, phase), (0.5 * size * direction, 2 * w, 2 * phase))


def _lissajous(size, speed, phase, direction, fixed) -> Waves:
    n, device = len(size), size.device
    ratios = torch.tensor([1.5, 2.0, 3.0], device=device)
    if fixed:
        ratio, size_y, phase_y = ratios[0], size * 0.7, torch.zeros(n, device=device)
    else:
        ratio = ratios[torch.randint(0, 3, (n,), device=device)]
        size_y = size * (0.5 + 0.5 * torch.rand(n, device=device))
        phase_y = 2 * math.pi * torch.rand(n, device=device)
    w = speed / torch.sqrt(size**2 + (size_y * ratio) ** 2)
    return _one_wave_per_axis((size, w, phase), (size_y, ratio * w, phase_y))


def _random_curve(size, speed, phase, direction, fixed) -> Waves:
    n, device = len(size), size.device
    generator = torch.Generator(device=device).manual_seed(0) if fixed else None

    def rand() -> torch.Tensor:
        return torch.rand(n, 2, NUM_WAVES, device=device, generator=generator)

    amp = 0.5 * size.view(n, 1, 1) * (0.4 + 0.6 * rand())
    freq = 0.3 + 0.9 * rand()
    bound = torch.sqrt(((amp * freq).sum(dim=-1) ** 2).sum(dim=-1))  # >= peak speed
    return amp, freq * (speed / bound).view(n, 1, 1), 2 * math.pi * rand()


_CURVES = {"circle": _circle, "figure8": _figure8, "lissajous": _lissajous, "random": _random_curve}
SHAPES = tuple(_CURVES)


class ReferenceBank:
    """The current trajectory of every environment, relative to the env origin."""

    def __init__(self, num_envs: int, device: str | torch.device = "cpu"):
        self.device = device
        self.amp = torch.zeros(num_envs, 3, NUM_WAVES, device=device)
        self.freq = torch.zeros(num_envs, 3, NUM_WAVES, device=device)
        self.phase = torch.zeros(num_envs, 3, NUM_WAVES, device=device)
        self.offset = torch.zeros(num_envs, 3, device=device)
        self.speed = torch.zeros(num_envs, device=device)
        self.size = torch.zeros(num_envs, device=device)

    def position(self, t: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        """Positions ``(n, 3)`` of the environments ``env_ids`` ``(n,)`` at the times ``t`` ``(n,)``."""
        arg = self.freq[env_ids] * t.view(-1, 1, 1) + self.phase[env_ids]
        return self.offset[env_ids] + (self.amp[env_ids] * torch.sin(arg)).sum(dim=-1)

    def velocity(self, t: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        """Velocities ``(n, 3)`` of the environments ``env_ids`` ``(n,)`` at the times ``t`` ``(n,)``."""
        arg = self.freq[env_ids] * t.view(-1, 1, 1) + self.phase[env_ids]
        return (self.amp[env_ids] * self.freq[env_ids] * torch.cos(arg)).sum(dim=-1)

    def sample(
        self,
        env_ids: torch.Tensor,
        *,
        shape_weights: dict[str, float] | None = None,
        size_range: tuple[float, float] = (0.8, 2.5),
        speed_range: tuple[float, float] = (0.3, 1.5),
        z_offset_range: tuple[float, float] = (-0.5, 0.5),
        z_amp_range: tuple[float, float] = (0.0, 0.5),
        fixed_shape: str | None = None,
        fixed_size: float | None = None,
        fixed_speed: float | None = None,
        fixed_z_amp: float | None = None,
    ) -> None:
        """Draw new trajectories for ``env_ids``. With ``fixed_shape`` phases and direction are not random either."""
        n, device = len(env_ids), self.device
        if n == 0:
            return
        fixed = fixed_shape is not None

        def rand() -> torch.Tensor:
            return torch.rand(n, device=device)

        def draw(value_range: tuple[float, float], value: float | None) -> torch.Tensor:
            if value is not None:
                return torch.full((n,), float(value), device=device)
            low, high = value_range
            return low + (high - low) * rand()

        if fixed:
            shape = torch.full((n,), SHAPES.index(fixed_shape), dtype=torch.long, device=device)
        else:
            weights = shape_weights or dict.fromkeys(SHAPES, 1.0)
            probs = torch.tensor([float(weights.get(s, 0.0)) for s in SHAPES], device=device)
            shape = torch.multinomial(probs / probs.sum(), n, replacement=True)
        size = draw(size_range, fixed_size)
        speed = draw(speed_range, fixed_speed)
        # The horizontal shape gets speed * cos(alpha) and the vertical wave speed * sin(alpha), so together they
        # never exceed the speed.
        if fixed:
            alpha = torch.full((n,), math.radians(20.0) if (fixed_z_amp or 0.0) > 0 else 0.0, device=device)
            phase_xy = torch.zeros(n, device=device)
            direction = torch.ones(n, device=device)
        else:
            alpha = math.radians(30.0) * rand()
            phase_xy = 2 * math.pi * rand()
            direction = torch.where(rand() < 0.5, -1.0, 1.0)
        speed_xy = speed * torch.cos(alpha)

        amp, freq, phase = (torch.zeros(n, 3, NUM_WAVES, device=device) for _ in range(3))
        for i, curve in enumerate(_CURVES.values()):
            m = shape == i
            if m.any():
                amp[m, :2], freq[m, :2], phase[m, :2] = curve(size[m], speed_xy[m], phase_xy[m], direction[m], fixed)

        z_amp = draw(z_amp_range, fixed_z_amp)
        z_freq = (0.5 if fixed else 0.3 + 0.4 * rand()) * speed / size
        amp[:, 2, -1] = torch.minimum(z_amp, speed * torch.sin(alpha) / z_freq.clamp(min=1e-6))
        freq[:, 2, -1] = z_freq
        phase[:, 2, -1] = 0.0 if fixed else 2 * math.pi * rand()

        self.amp[env_ids], self.freq[env_ids], self.phase[env_ids] = amp, freq, phase
        self.offset[env_ids] = 0.0
        self.offset[env_ids, 2] = draw(z_offset_range, 0.0 if fixed else None)
        self.speed[env_ids] = speed
        self.size[env_ids] = size
