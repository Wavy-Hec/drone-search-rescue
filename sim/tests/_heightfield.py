"""Made-up terrain for the tests of the map and of the figures."""

from __future__ import annotations

import numpy as np


def heightfield_mesh(height, half: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh ``(vertices, faces)`` of z = ``height(x, y)`` over a square that reaches ``half`` to each side."""
    xs = np.arange(-half, half + 1e-9, step)
    n = len(xs)
    x, y = (a.ravel() for a in np.meshgrid(xs, xs))
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()  # lower left corner of every cell
    faces = np.concatenate([np.column_stack([a, a + 1, a + n + 1]), np.column_stack([a, a + n + 1, a + n])])
    return np.column_stack([x, y, height(x, y)]), faces
