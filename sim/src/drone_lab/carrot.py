"""The carrot: a target that slides along a path and that a position-tracking policy chases.

The policy learned to fly to a fixed point from at most 1 m away per axis. So the carrot never runs further ahead of the
drone than ``max_lead``, and the offset the policy sees is clamped. A trajectory-tracking policy follows the same carrot
as a moving reference. All functions work on a batch of environments ``E``.
"""

from __future__ import annotations

import numpy as np
import torch

from .paths import resample_polyline


def pad_paths(
    paths: list[np.ndarray], ds: float, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resample the paths every ``ds`` metres or less and pad them to the same number of points ``P``.

    Returns the points ``(E, P, 3)``, the arclength at each point ``(E, P)`` and the path lengths ``(E,)``. Shorter
    paths repeat their last point.
    """
    resampled = [resample_polyline(p, ds) for p in paths]
    num_points = max(len(points) for points, _ in resampled)
    padded = np.zeros((len(paths), num_points, 3), dtype=np.float32)
    arclength = np.zeros((len(paths), num_points), dtype=np.float32)
    for i, (points, s) in enumerate(resampled):
        padded[i, : len(points)], padded[i, len(points) :] = points, points[-1]
        arclength[i, : len(s)], arclength[i, len(s) :] = s, s[-1]
    arclength_t = torch.as_tensor(arclength, device=device)
    return torch.as_tensor(padded, device=device), arclength_t, arclength_t[:, -1].clone()


def interpolate_path(
    points: torch.Tensor, arclength: torch.Tensor, s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The point ``(E, 3)`` at arclength ``s`` ``(E,)`` of every path, and the index of the segment it lies on.

    ``s`` is clamped to the path.
    """
    s = torch.minimum(torch.clamp(s, min=0.0), arclength[:, -1])
    idx = torch.searchsorted(arclength.contiguous(), s.unsqueeze(-1).contiguous(), right=True).squeeze(-1) - 1
    idx = idx.clamp(0, points.shape[1] - 2)
    s0 = arclength.gather(1, idx.unsqueeze(-1)).squeeze(-1)
    s1 = arclength.gather(1, (idx + 1).unsqueeze(-1)).squeeze(-1)
    t = ((s - s0) / (s1 - s0).clamp(min=1e-9)).clamp(0.0, 1.0)
    gather_idx = idx.view(-1, 1, 1).expand(-1, 1, 3)
    p0 = points.gather(1, gather_idx).squeeze(1)
    p1 = points.gather(1, gather_idx + 1).squeeze(1)
    return p0 + t.unsqueeze(-1) * (p1 - p0), idx


def advance_carrot(
    s: torch.Tensor,
    points: torch.Tensor,
    arclength: torch.Tensor,
    drone_pos: torch.Tensor,
    speed: float | torch.Tensor,
    dt: float,
    max_lead: float,
    slow_lead: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move the carrot at ``speed`` from arclength ``s``, but never more than ``max_lead`` away from the drone.

    The speed is scaled by a gate that falls from 1 at a distance of ``slow_lead`` to 0 at ``max_lead``. Returns the new
    arclength ``(E,)``, the carrot position ``(E, 3)`` and the gate ``(E,)``.
    """
    slow_lead = min(float(slow_lead), float(max_lead) - 1e-6)
    carrot, _ = interpolate_path(points, arclength, s)
    dist = torch.linalg.norm(carrot - drone_pos, dim=-1)
    gate = ((max_lead - dist) / (max_lead - slow_lead)).clamp(0.0, 1.0)
    step = speed * gate * dt
    s_full = torch.minimum(s + step, arclength[:, -1])
    carrot_full, _ = interpolate_path(points, arclength, s_full)
    ok = torch.linalg.norm(carrot_full - drone_pos, dim=-1) <= max_lead
    # A step that would end too far away is cut to the lead that is left. Rejecting it instead makes a fast carrot
    # stop and go, and stall for good once speed * dt >= max_lead.
    s_short = torch.minimum(s + torch.minimum(step, (max_lead - dist).clamp(min=0.0)), arclength[:, -1])
    carrot_short, _ = interpolate_path(points, arclength, s_short)
    return torch.where(ok, s_full, s_short), torch.where(ok.unsqueeze(-1), carrot_full, carrot_short), gate


def path_reference(
    points: torch.Tensor,
    arclength: torch.Tensor,
    s_prev: torch.Tensor,
    s_new: torch.Tensor,
    dt: float,
    lookahead_times: tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """What a trajectory-tracking policy sees of a carrot that moved from ``s_prev`` to ``s_new`` in one step.

    Returns its velocity ``(E, 3)`` and the points ``(E, L, 3)`` it reaches after the ``L`` look-ahead times if it keeps
    its speed. The points stop at the end of the path.
    """
    carrot_prev, _ = interpolate_path(points, arclength, s_prev)
    carrot_new, _ = interpolate_path(points, arclength, s_new)
    ref_vel = (carrot_new - carrot_prev) / dt
    speed = (s_new - s_prev) / dt
    ahead = [interpolate_path(points, arclength, s_new + speed * t)[0] for t in lookahead_times]
    return ref_vel, torch.stack(ahead, dim=1)


def clamp_offset(
    offset: torch.Tensor, max_norm: float | None, per_axis_limit: tuple[float, float, float] | None = None
) -> torch.Tensor:
    """Limit offsets ``(E, 3)`` to a ball of radius ``max_norm`` (keeping their direction), then to a box."""
    if max_norm is not None:
        norm = torch.linalg.norm(offset, dim=-1, keepdim=True)
        offset = offset * (float(max_norm) / norm.clamp(min=1e-9)).clamp(max=1.0)
    if per_axis_limit is not None:
        limit = torch.as_tensor(per_axis_limit, dtype=offset.dtype, device=offset.device)
        offset = torch.maximum(torch.minimum(offset, limit), -limit)
    return offset
