"""Sensor noise added to the TELEMETRY, SCAN and CAMERA messages as they arrive at the station.

In the simulator pose, depth and ray hits are exact. With this, one recorded mission can be replayed as if the drone
had real sensors, at any noise level (``gcs.py --noise``, ``scripts/noise_sweep.py``). Ground truth is never changed.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from .geometry import quat_from_euler, quat_multiply
from .protocol import CAMERA, SCAN, TELEMETRY, Message

KEYS = {  # names in a noise specification such as "pos=0.5,seed=1"
    "pos": "pos_bias_m",
    "pos_white": "pos_white_m",
    "att": "att_bias_deg",
    "att_white": "att_white_deg",
    "tau": "tau_s",
    "depth": "depth_rel",
    "dropout": "depth_dropout",
    "scan": "scan_z_m",
    "lag": "time_offset_s",
    "seed": "seed",
}


@dataclass
class NoiseCfg:
    """Noise levels, as standard deviations per axis unless stated otherwise. 0 switches a source off."""

    seed: int = 0
    pos_bias_m: float = 0.0  # slowly drifting position error
    pos_white_m: float = 0.0  # position error drawn anew at every time step
    att_bias_deg: float = 0.0  # slowly drifting error of roll, pitch and yaw
    att_white_deg: float = 0.0  # attitude error drawn anew at every time step
    tau_s: float = 30.0  # correlation time of the drifting errors
    depth_rel: float = 0.0  # depth error per pixel, as a fraction of the depth
    depth_dropout: float = 0.0  # fraction of the depth pixels that are lost (inf)
    scan_z_m: float = 0.0  # height error per ray hit
    time_offset_s: float = 0.0  # the camera image gets the pose of this much later

    def __post_init__(self) -> None:
        stds = (self.pos_bias_m, self.pos_white_m, self.att_bias_deg, self.att_white_deg, self.depth_rel, self.scan_z_m)
        if min(stds) < 0 or not 0 <= self.depth_dropout <= 1 or self.tau_s <= 0 or self.seed < 0:
            raise ValueError("noise levels and the seed must be 0 or more, dropout between 0 and 1 and tau above 0")

    @property
    def active(self) -> bool:
        """Any noise source is switched on."""
        return any(value != 0 for name, value in self.to_dict().items() if name not in ("seed", "tau_s"))

    def to_dict(self) -> dict:
        """The settings as a plain dict."""
        return dataclasses.asdict(self)

    def spec(self) -> str:
        """The settings that differ from the defaults, as :func:`parse_noise` reads them."""
        default = NoiseCfg().to_dict()
        mine = self.to_dict()
        return ",".join(f"{key}={mine[name]:g}" for key, name in KEYS.items() if mine[name] != default[name])


def parse_noise(spec: str) -> NoiseCfg:
    """The settings of a specification such as ``"pos=0.5,seed=1"``. ValueError for an unknown key or a bad value."""
    values: dict = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in KEYS:
            raise ValueError(f"unknown noise setting {key!r} (valid: {', '.join(KEYS)})")
        try:
            values[KEYS[key]] = int(value) if key == "seed" else float(value)
        except ValueError:
            raise ValueError(f"noise setting {item!r}: write {key}=NUMBER") from None
    return NoiseCfg(**values)


def _vec3(value: list | None) -> np.ndarray:
    """A vector from a message; zeros when the message does not carry it."""
    return np.zeros(3) if value is None else np.asarray(value, dtype=np.float64).reshape(3)


def _move_pose(fields: dict, shift: np.ndarray, turn: np.ndarray) -> None:
    """Move ``pos`` by ``shift`` [m] and turn ``quat`` by the small angles ``turn`` [rad], both along the world axes."""
    fields["pos"] = (np.asarray(fields["pos"], dtype=np.float64).reshape(3) + shift).tolist()
    fields["quat"] = quat_multiply(quat_from_euler(*turn), fields["quat"]).tolist()


class _DroneNoise:
    """The errors of one drone. It has one state estimate, so all its messages of one time step share one pose error."""

    def __init__(self, cfg: NoiseCfg, drone_id: int):
        self.cfg = cfg
        # two streams, so that pixel noise leaves the pose error of a seed as it was
        self.pose_rng = np.random.default_rng([cfg.seed, drone_id, 0])
        self.pixel_rng = np.random.default_rng([cfg.seed, drone_id, 1])
        self.t: float | None = None  # the time step pos_err and att_err belong to
        self.pos_bias = np.zeros(3)  # drifting parts [m], [rad]
        self.att_bias = np.zeros(3)
        self.pos_err = np.zeros(3)  # drifting and white part together
        self.att_err = np.zeros(3)
        self.vel = np.zeros(3)  # true rates of the last telemetry [m/s], [rad/s]
        self.ang_vel = np.zeros(3)

    def advance(self, t: float | None) -> None:
        """Draw the pose error of time step ``t`` [s], if it is a new one."""
        if t is None or t == self.t:
            return
        cfg = self.cfg
        # First-order Gauss-Markov process: keep a part of the old value and add noise that restores the variance.
        # abs() because the clock starts again with a new mission.
        keep = 0.0 if self.t is None else math.exp(-abs(t - self.t) / cfg.tau_s)
        fresh = math.sqrt(1.0 - keep * keep)
        n = self.pose_rng.standard_normal((4, 3))
        self.pos_bias = keep * self.pos_bias + fresh * cfg.pos_bias_m * n[0]
        self.att_bias = keep * self.att_bias + fresh * math.radians(cfg.att_bias_deg) * n[1]
        self.pos_err = self.pos_bias + cfg.pos_white_m * n[2]
        self.att_err = self.att_bias + math.radians(cfg.att_white_deg) * n[3]
        self.t = t

    def noisy_points(self, points: np.ndarray) -> np.ndarray:
        """The ray hits (N, 3) with the position error and the height noise. Misses (inf, NaN) stay as they are."""
        out = np.array(points)
        rows = out.reshape(-1, 3)  # a view
        hit = np.isfinite(rows).all(axis=1)
        rows[hit] += self.pos_err
        if self.cfg.scan_z_m:
            rows[hit, 2] += self.cfg.scan_z_m * self.pixel_rng.standard_normal(int(hit.sum()))
        return out

    def noisy_depth(self, depth: np.ndarray) -> np.ndarray:
        """The depth image with an error proportional to the depth, and with lost pixels (inf)."""
        out = np.array(depth)
        if self.cfg.depth_rel:
            out *= 1.0 + self.cfg.depth_rel * self.pixel_rng.standard_normal(out.shape)
        if self.cfg.depth_dropout:
            out[self.pixel_rng.random(out.shape) < self.cfg.depth_dropout] = np.inf
        return out


class NoiseInjector:
    """Adds the noise of a :class:`NoiseCfg` to the messages of a link.

    A message with another ``t`` starts the next time step of its drone. The link keeps the order in which the
    simulator sends them, so the messages of one step follow each other."""

    def __init__(self, cfg: NoiseCfg):
        self.cfg = cfg
        self._drones: dict[int, _DroneNoise] = {}

    def apply(self, msg: Message) -> Message:
        """A noisy copy of ``msg``, or ``msg`` itself if there is nothing to add to it."""
        if not self.cfg.active or msg.type not in (TELEMETRY, SCAN, CAMERA):
            return msg
        try:
            return self._noisy(msg)
        except (KeyError, TypeError, ValueError):  # its fields are incomplete: the station reports that later
            return msg

    def _noisy(self, msg: Message) -> Message:
        cfg = self.cfg
        if msg.drone_id not in self._drones:
            self._drones[msg.drone_id] = _DroneNoise(cfg, msg.drone_id)
        drone = self._drones[msg.drone_id]
        drone.advance(msg.t)
        fields, arrays = dict(msg.fields), dict(msg.arrays)
        if msg.type == TELEMETRY:
            drone.vel = _vec3(fields.get("vel"))
            drone.ang_vel = _vec3(fields.get("ang_vel"))
            _move_pose(fields, drone.pos_err, drone.att_err)
        elif msg.type == SCAN:  # the scanner hangs in a gimbal: an attitude error does not move its points
            if arrays.get("points") is not None:
                arrays["points"] = drone.noisy_points(arrays["points"])
            if fields.get("origin") is not None:
                fields["origin"] = (_vec3(fields["origin"]) + drone.pos_err).tolist()
        else:
            shift = drone.pos_err + cfg.time_offset_s * drone.vel
            turn = drone.att_err + cfg.time_offset_s * drone.ang_vel
            _move_pose(fields, shift, turn)
            if arrays.get("depth") is not None:
                arrays["depth"] = drone.noisy_depth(arrays["depth"])
        return dataclasses.replace(msg, fields=fields, arrays=arrays)
