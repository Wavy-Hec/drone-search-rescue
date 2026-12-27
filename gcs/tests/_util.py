"""Helpers for the tests."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from drone_gcs.link import Receiver
from drone_gcs.mapping import GridSpec
from drone_gcs.protocol import Message
from drone_gcs.sim.fake_world import FakeWorld

ROOT = Path(__file__).resolve().parents[1]


def short_tmpdir(prefix: str = "dgcs") -> str:
    """A temporary folder. Its path must be short, because a UNIX socket path has less than 108 bytes."""
    base = os.environ.get("TMPDIR") or "/tmp"
    if len(base) > 80:
        base = "/tmp"
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def rmtree(path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Wait up to ``timeout`` seconds until ``condition()`` holds; returns whether it does."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def collect(rx: Receiver, n: int, timeout: float = 5.0) -> list[Message]:
    """The next ``n`` messages of ``rx``, or fewer after ``timeout`` seconds."""
    out = []

    def enough():
        out.extend(rx.drain())
        return len(out) >= n

    wait_for(enough, timeout)
    return out


def truth_on_grid(world: FakeWorld, grid: GridSpec) -> np.ndarray:
    """Mean terrain height over each cell of ``grid``."""
    k = max(1, math.ceil(grid.resolution / world.grid.resolution))  # samples per cell and axis
    offset = (np.arange(k) + 0.5) / k * grid.resolution
    xs = grid.x_min + np.arange(grid.nx)[:, None] * grid.resolution + offset
    ys = grid.y_min + np.arange(grid.ny)[:, None] * grid.resolution + offset
    heights = world.height_at(*np.meshgrid(xs.reshape(-1), ys.reshape(-1)))
    return heights.reshape(grid.ny, k, grid.nx, k).mean(axis=(1, 3)).astype(np.float32)


def dashboard_ui(**changes) -> dict:
    """What ``GCSApp.ui_dict()`` hands the dashboard, with ``changes``."""
    link = {"connected": True, "msg_rate": 50.0, "byte_rate": 1e6, "bytes": 8.1e9, "label": "unix:x.sock", "dropped": 0}
    ui = {
        "layer": "elevation",
        "stat": "mean",
        "show_gt": False,
        "active_drone": 0,
        "detector_on": True,
        "link": link,
        "detector": {"on": True, "name": "colour blobs", "kind": "blob", "ms": 3.0, "fps": 5.0, "failed": 0},
        "recording": False,
        "rec_seconds": 0.0,
    }
    return ui | changes


class FakeTensor:
    """Has the methods of a torch tensor that the link uses, and records how many elements leave the 'GPU'."""

    def __init__(self, a, transferred: list[int] | None = None):
        self.a = np.asarray(a)
        self.transferred = [] if transferred is None else transferred

    def __getitem__(self, i):
        return FakeTensor(self.a[i], self.transferred)

    def detach(self):
        return self

    def cpu(self):
        self.transferred.append(self.a.size)
        return self

    def numpy(self):
        return self.a


class FakeProxy:
    """Looks like Isaac Lab's ProxyArray, which has ``.torch`` and ``.warp`` and forwards all else to the tensor."""

    def __init__(self, a):
        self.tensor = FakeTensor(a)
        self.forwarded: list[str] = []

    @property
    def torch(self):
        return self.tensor

    @property
    def warp(self):
        return None

    def __getattr__(self, name):
        self.forwarded.append(name)
        return getattr(self.tensor, name)
