"""A survey without a simulator: a point mass follows the carrot over the terrain mesh, in place of the trained policy.

The path, the carrot, the mapping rays and the files are the same as in Isaac Sim, so the whole pipeline runs on the
CPU. How closely the drone follows its path says nothing about the policy.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .carrot import advance_carrot, clamp_offset, interpolate_path, pad_paths
from .mapping import ElevationMapper, GridSpec, MeshHeightQuery, grid_offsets
from .paths import Area
from .survey_io import TrajectoryRecorder, columns, hit_rows

STEP_DT = 0.1  # [s], the policy step in the simulator
MAX_LEAD = 1.0  # the carrot stops this far ahead of the drone [m]
SLOW_LEAD = 0.7  # and slows down from here on [m]

# crude model of the tracking policy: pulled to the carrot like a damped spring, with limits
KP = 4.0  # [1/s^2]
KD = 3.2  # [1/s]
MAX_ACCEL = 4.0  # [m/s^2]
MAX_SPEED = 3.0  # [m/s]


def _limit_norm(vectors: np.ndarray, limit: float) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors * np.minimum(1.0, limit / np.maximum(norm, 1e-9))


def _quat_from_euler(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Quaternions (N, 4) in the order x, y, z, w."""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    qw = cy * cr * cp + sy * sr * sp
    return np.stack([qx, qy, qz, qw], axis=-1)


def simulate_survey(
    vertices: np.ndarray,
    faces: np.ndarray,
    waypoints: list[np.ndarray],
    *,
    area: Area,
    speed: float,
    map_resolution: float,
    position_noise: float,
    max_time: float | None,
) -> tuple[TrajectoryRecorder, ElevationMapper, list[np.ndarray]]:
    """Fly every drone along its waypoints; returns the flight, the ray hits, and the rows for ``hits.npy``."""
    rng = np.random.default_rng(0)
    terrain = MeshHeightQuery(vertices, faces)
    num = len(waypoints)
    path, arc, length = pad_paths(waypoints, 0.25)
    path_end = path[:, -1].numpy()  # shorter paths are padded with their last point
    offsets = grid_offsets()
    mapper = ElevationMapper(GridSpec.for_survey(area, map_resolution))
    recorder = TrajectoryRecorder()
    hits_log = []

    s = torch.zeros(num)
    pos = path[:, 0].numpy().astype(np.float64)
    vel = np.zeros((num, 3))
    finished = np.zeros(num, dtype=bool)
    if max_time is None:
        max_time = 2.5 * float(length.max()) / max(speed, 1e-3) + 60.0
    for step in range(math.ceil(max_time / STEP_DT)):
        t = (step + 1) * STEP_DT
        s, carrot, gate = advance_carrot(
            s, path, arc, torch.as_tensor(pos, dtype=torch.float32), speed, STEP_DT, MAX_LEAD, SLOW_LEAD
        )
        carrot = carrot.numpy().astype(np.float64)
        _, segment = interpolate_path(path, arc, s)

        acc = _limit_norm(KP * (carrot - pos) - KD * vel, MAX_ACCEL)
        vel = _limit_norm(vel + acc * STEP_DT, MAX_SPEED)
        pos = pos + vel * STEP_DT
        if position_noise > 0:
            pos = pos + rng.normal(0.0, position_noise, size=pos.shape)
        # the tilt a quadrotor needs for this acceleration
        pitch = np.arctan2(acc[:, 0], 9.81)
        roll = -np.arctan2(acc[:, 1], 9.81)
        yaw = np.zeros(num)

        ids = np.nonzero(~finished)[0]
        # float32 like the ray hits of the simulator: rounded only when stored, a ray at a vertical step could end
        # up on the other side of it
        ray_xy = (pos[ids, None, :2] + offsets[None]).reshape(-1, 2).astype(np.float32).astype(np.float64)
        hits = np.column_stack([ray_xy, terrain(ray_xy)])
        mapper.add(hits)
        if step % 5 == 0:
            hits_log.append(hit_rows(t, ids, hits, stride=4))

        offset = clamp_offset(torch.as_tensor(pos - carrot, dtype=torch.float32), MAX_LEAD, 1.0).numpy()
        recorder.record(
            step=step,
            time=t,
            env=ids,
            **columns("x y z", pos[ids]),
            **columns("qx qy qz qw", _quat_from_euler(roll, pitch, yaw)[ids]),
            roll=roll[ids],
            pitch=pitch[ids],
            yaw=yaw[ids],
            **columns("vx vy vz", vel[ids]),
            wx=0.0,
            wy=0.0,
            wz=0.0,
            speed=np.linalg.norm(vel[ids], axis=1),
            **columns("carrot_x carrot_y carrot_z", carrot[ids]),
            carrot_dist=np.linalg.norm(pos[ids] - carrot[ids], axis=1),
            path_s=s[ids],
            progress=(s / length)[ids],
            path_index=segment[ids],
            **columns("obs_dx obs_dy obs_dz", offset[ids]),
            gate=gate[ids],
        )
        finished |= (s >= length - 1e-4).numpy() & (np.linalg.norm(pos - path_end, axis=1) < 0.3)
        if finished.all():
            break
    return recorder, mapper, hits_log
