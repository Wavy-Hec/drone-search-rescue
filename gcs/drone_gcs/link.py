# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The link between the simulator (``Sender``) and the ground station (``Receiver``) over a UNIX or TCP socket.

The station listens, the simulator connects. The simulator imports this module in its own Python environment, so it
needs only the standard library and numpy.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import itertools
import logging
import os
import socket
import stat
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .message_queue import BoundedMessageQueue
from .protocol import (
    CAMERA,
    CONTROL_TYPES,
    END,
    GT_OBJECTS,
    GT_TERRAIN,
    HELLO,
    LATCHED_TYPES,
    MISSION,
    PREFIX_SIZE,
    PROTOCOL_VERSION,
    SCAN,
    TELEMETRY,
    Message,
    ProtocolError,
    decode_message,
    encode_frame,
    jsonable,
    parse_prefix,
    to_numpy,
)

log = logging.getLogger("drone_gcs.link")

SOCKET_BUFFER = 8 << 20  # bytes: a few camera frames
UNIX_PATH_MAX = 107  # bytes, a limit of the operating system
CONNECT_TIMEOUT = 1.0  # s
AREA_KEYS = ("x_min", "x_max", "y_min", "y_max")


def default_address() -> str:
    """``$DRONE_GCS_ADDR``, else a UNIX socket in ``$XDG_RUNTIME_DIR`` or ``/tmp``."""
    env = os.environ.get("DRONE_GCS_ADDR")
    if env:
        return env
    run = os.environ.get("XDG_RUNTIME_DIR")
    if run and os.access(run, os.W_OK):
        return f"unix:{run}/drone_gcs.sock"
    return f"unix:/tmp/drone_gcs-{os.getuid()}.sock"


def parse_address(address: str) -> tuple[int, Any, str]:
    """Socket family, socket address and full name of ``unix:/path``, ``/path``, ``tcp://host:port`` or ``:port``."""
    address = address.strip()
    if address.startswith(("unix:", "/", "./", "~")) or address.endswith(".sock"):
        path = address.removeprefix("unix://").removeprefix("unix:")
        path = os.path.abspath(os.path.expanduser(path))
        if len(path.encode()) > UNIX_PATH_MAX:
            raise ValueError(f"UNIX socket path longer than {UNIX_PATH_MAX} bytes: {path}")
        return socket.AF_UNIX, path, f"unix:{path}"
    host, colon, port = address.removeprefix("tcp://").rpartition(":")
    if not colon or not port.isdecimal():
        raise ValueError(f"cannot parse link address {address!r} (use unix:/path or tcp://host:port)")
    host = host.strip("[]") or "127.0.0.1"
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    return family, (host, int(port)), f"tcp://{host}:{int(port)}"


def never_raises(method: Callable[..., bool]) -> Callable[..., bool]:
    """For methods called from the simulation loop: an error is logged by ``self._fail`` and gives ``False``."""

    @functools.wraps(method)
    def wrapper(self, *args: Any, **kwargs: Any) -> bool:
        try:
            return method(self, *args, **kwargs)
        except Exception as e:
            return self._fail(method.__name__, e)

    return wrapper


class _RateLimitedLog:
    """Logs each kind of message at most once in 10 seconds, with the number of those left out."""

    INTERVAL = 10.0  # s

    def __init__(self):
        self._last: dict[str, float] = {}
        self._suppressed: collections.Counter = collections.Counter()

    def __call__(self, level: int, kind: str, text: str) -> None:
        now = time.monotonic()
        if kind in self._last and now - self._last[kind] < self.INTERVAL:
            self._suppressed[kind] += 1
            return
        self._last[kind] = now
        suppressed = self._suppressed.pop(kind, 0)
        log.log(level, "drone_gcs.link: %s%s", text, f" (+{suppressed} similar suppressed)" if suppressed else "")


@dataclass(eq=False)
class _Outgoing:
    """A message on its way to the station."""

    type: str
    fields: dict
    arrays: dict = field(default_factory=dict)
    drone_id: int = 0
    encodings: dict | None = None
    latched: dict = field(default_factory=dict)  # the MISSION and ground truth it was sent under

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays.values()) + 256  # about the size of a header


def _vec(x: Any, n: int, name: str) -> list[float]:
    a = np.asarray(to_numpy(x), dtype=np.float64)
    if a.size != n:
        raise ValueError(f"{name} must have {n} values, got shape {a.shape}")
    return a.reshape(-1).tolist()


def _copy(x: Any, dtype: Any) -> np.ndarray:
    """The simulator may overwrite its buffers as soon as a ``send_*`` call returns."""
    return np.array(to_numpy(x), dtype=dtype, order="C")


def area_dict(area: Any) -> dict[str, float]:
    """The survey rectangle [m] from a dict, an object with these attributes or ``(x_min, x_max, y_min, y_max)``."""
    if isinstance(area, dict):
        area = [area[k] for k in AREA_KEYS]
    elif hasattr(area, "x_min"):
        area = [getattr(area, k) for k in AREA_KEYS]
    d = dict(zip(AREA_KEYS, _vec(area, 4, "area"), strict=True))
    if not (d["x_max"] > d["x_min"] and d["y_max"] > d["y_min"]):
        raise ValueError(f"degenerate area {d}")
    return d


class Sender:
    """The simulator's end. The ``send_*`` methods copy a message into a queue and return at once (``send_end`` waits a
    little). They never raise: what cannot be sent is logged, and they return ``False``.

    A background thread connects, and writes the messages in the order of the calls. If the station is slow or absent
    the queue drops the oldest data. Keywords a method does not know are sent along as extra fields (PROTOCOL.md)."""

    def __init__(
        self,
        address: str | None = None,
        *,
        name: str = "sim",
        camera_queue: int = 2,  # camera frames kept while the station is behind
        send_timeout: float = 5.0,  # s per write
        reconnect_min: float = 0.2,  # s between two attempts, growing to reconnect_max
        reconnect_max: float = 2.0,
        sndbuf: int = SOCKET_BUFFER,
    ):
        self._family, self._sockaddr, self.address_str = parse_address(address or default_address())
        self.name = name
        self.last_error = ""
        self._send_timeout = send_timeout
        self._reconnect_min = reconnect_min
        self._reconnect_max = reconnect_max
        self._sndbuf = sndbuf
        self._queue = BoundedMessageQueue({CAMERA: camera_queue, SCAN: 256, TELEMETRY: 512}, max_bytes=256 << 20)
        # (type, drone_id) -> the newest MISSION / GT_OBJECTS / GT_TERRAIN, in the order of the calls. Replaced and
        # never changed, because every queued message keeps the one it was sent under.
        self._latched: dict[tuple[str, int], _Outgoing] = {}
        self._mission_id: str | None = None
        self._lock = threading.Lock()  # for the two above and the order in the queue
        self._sock: socket.socket | None = None
        self._busy = False  # connecting, or telling a new station the mission
        self._closed = False
        self._stop = threading.Event()
        self._seq = itertools.count()
        self._started = time.time()
        self._stats: collections.Counter = collections.Counter()
        self._log = _RateLimitedLog()
        self._thread = threading.Thread(target=self._run, name="drone_gcs-sender", daemon=True)
        self._thread.start()

    @property
    def connected(self) -> bool:
        """A station is connected."""
        return self._sock is not None

    def wait_connected(self, timeout: float = 5.0) -> bool:
        """Wait up to ``timeout`` seconds for a station; returns whether there is one."""
        deadline = time.monotonic() + timeout
        while not self.connected and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.connected

    def _idle(self) -> bool:
        return self.connected and not self._busy and self._queue.pending() == 0

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to ``timeout`` seconds until everything is written; returns whether it is."""
        deadline = time.monotonic() + timeout
        while not self._idle() and time.monotonic() < deadline:
            time.sleep(0.005)
        return self._idle()

    def close(self, flush_timeout: float = 1.0) -> None:
        """Flush, stop the thread and close the socket."""
        if self._closed:
            return
        try:
            self.flush(flush_timeout)
        finally:  # also when Ctrl-C ends the wait
            self._closed = True
            self._stop.set()
            self._queue.wake()
            self._thread.join(timeout=2.0)
            self._disconnect(quiet=True)  # also ends a write that is still stuck

    def stats(self) -> dict:
        """What was sent and dropped so far, and the state of the link."""
        dropped = dict(self._queue.dropped)
        return {
            **self._stats,
            "dropped": sum(dropped.values()),
            "dropped_by_type": dropped,
            "queued": len(self._queue),
            "queued_bytes": self._queue.nbytes,
            "connected": self.connected,
            "address": self.address_str,
        }

    @never_raises
    def send_mission(
        self,
        area: Any,
        resolution: float,
        planned_path: Any = None,
        survey_altitude: float | None = None,
        *,
        mission_id: str | None = None,
        name: str | None = None,
        ground_z: float | None = None,
        z_range: Any = None,
        drone_id: int = 0,
        **extra: Any,
    ) -> bool:
        """Announce a survey: area, map cell size [m], planned path (N, 2 or 3) [m] and altitude (world z [m])."""
        if resolution <= 0:
            raise ValueError("resolution must be > 0")
        fields: dict[str, Any] = {
            "area": area_dict(area),
            "resolution": float(resolution),
            "mission_id": mission_id or f"{name or 'mission'}-{int(time.time() * 1000)}",
            "name": name or "survey",
        }
        if survey_altitude is not None:
            fields["survey_altitude"] = float(survey_altitude)
        if ground_z is not None:
            fields["ground_z"] = float(ground_z)
        if z_range is not None:
            fields["z_range"] = _vec(z_range, 2, "z_range")
        arrays = {}
        if planned_path is not None:
            path = _copy(planned_path, np.float64)
            if path.ndim != 2 or path.shape[1] not in (2, 3):
                raise ValueError(f"planned_path must be (N, 2) or (N, 3), got {path.shape}")
            if path.shape[1] == 2:
                path = np.column_stack([path, np.full(len(path), fields.get("survey_altitude", 0.0))])
            arrays["planned_path"] = path
        return self._send(MISSION, fields | extra, arrays, drone_id)

    @never_raises
    def send_telemetry(
        self,
        t: float,
        pos: Any,
        quat: Any,
        vel: Any = None,
        *,
        wp_index: int | None = None,
        carrot: Any = None,
        ang_vel: Any = None,
        drone_id: int = 0,
        **extra: Any,
    ) -> bool:
        """State of the drone at sim time ``t`` [s]: ``quat`` is **(w, x, y, z)**, body to world, the rest is in the
        world frame [m, m/s, rad/s]. ``carrot`` is the point it follows, ``wp_index`` the waypoint it heads for."""
        fields: dict[str, Any] = {"t": float(t), "pos": _vec(pos, 3, "pos"), "quat": _vec(quat, 4, "quat")}
        for name, value in (("vel", vel), ("ang_vel", ang_vel), ("carrot", carrot)):
            if value is not None:
                fields[name] = _vec(value, 3, name)
        if wp_index is not None:
            fields["wp_index"] = int(wp_index)
        return self._send(TELEMETRY, fields | extra, {}, drone_id)

    @never_raises
    def send_scan(
        self, t: float, points: Any, valid: Any = None, origin: Any = None, *, drone_id: int = 0, **extra: Any
    ) -> bool:
        """Ray hits (N, 3) [m, world], inf or NaN for a miss, with an optional mask (N,) and the sensor's position."""
        arrays = {"points": _copy(points, np.float32).reshape(-1, 3)}
        if valid is not None:
            arrays["valid"] = _copy(valid, bool).reshape(-1)
            if len(arrays["valid"]) != len(arrays["points"]):
                raise ValueError(f"valid has {len(arrays['valid'])} entries for {len(arrays['points'])} points")
        fields: dict[str, Any] = {"t": float(t)}
        if origin is not None:
            fields["origin"] = _vec(origin, 3, "origin")
        return self._send(SCAN, fields | extra, arrays, drone_id)

    @never_raises
    def send_camera(
        self,
        t: float,
        rgb: Any,
        K: Any,
        pos: Any,
        quat: Any,
        depth: Any = None,
        *,
        jpeg: bool = False,
        frame_id: int | None = None,
        drone_id: int = 0,
        **extra: Any,
    ) -> bool:
        """Camera frame: uint8 image (H, W, 3), intrinsics (3, 3), position [m, world] and orientation
        **(w, x, y, z)** of the ROS optical frame (x right, y down, z forward) to the world, and optionally the depth
        (H, W) as the distance to the image plane [m]."""
        rgb = to_numpy(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
            raise ValueError(f"rgb must be uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
        height, width = rgb.shape[:2]
        arrays = {"rgb": _copy(rgb[..., :3], np.uint8)}  # without an alpha channel
        if depth is not None:
            depth = _copy(depth, np.float32)
            if depth.shape not in ((height, width), (height, width, 1)):
                raise ValueError(f"depth shape {depth.shape} != image shape {(height, width)}")
            arrays["depth"] = depth.reshape(height, width)
        fields = {
            "t": float(t),
            "K": np.asarray(to_numpy(K), dtype=np.float64).reshape(3, 3).tolist(),
            "width": width,
            "height": height,
            "pos": _vec(pos, 3, "pos"),
            "quat": _vec(quat, 4, "quat"),
            "camera": "cam0",
            "convention": "ros_optical",
            "pixel_center": 0.5,
        }
        if frame_id is not None:
            fields["frame_id"] = int(frame_id)
        return self._send(CAMERA, fields | extra, arrays, drone_id, {"rgb": "jpeg"} if jpeg else None)

    @never_raises
    def send_gt_objects(self, objects: Any, *, drone_id: int = 0) -> bool:
        """Ground truth, for the evaluation only: ``{"class", "pos": [x, y, z], "id"?, "size"?}`` or
        ``(class, (x, y, z))`` per object."""
        sent = []
        for i, obj in enumerate(objects):
            d = dict(obj) if isinstance(obj, dict) else {"class": obj[0], "pos": obj[1]}
            sent.append({"id": i, **d, "class": str(d["class"]), "pos": _vec(d["pos"], 3, "pos")})
        return self._send(GT_OBJECTS, {"objects": sent}, {}, drone_id)

    @never_raises
    def send_gt_terrain(
        self, heights: Any, x_min: float, y_min: float, resolution: float, *, drone_id: int = 0
    ) -> bool:
        """True terrain height (ny, nx) [m, world z], for the evaluation only. ``x_min`` and ``y_min`` are the outer
        edges of cell (0, 0), row 0 is the south, NaN means unknown."""
        heights = _copy(heights, np.float32)
        if heights.ndim != 2:
            raise ValueError(f"heights must be (ny, nx), got {heights.shape}")
        if resolution <= 0:
            raise ValueError("resolution must be > 0")
        fields = {"x_min": float(x_min), "y_min": float(y_min), "resolution": float(resolution)}
        return self._send(GT_TERRAIN, fields, {"heights": heights}, drone_id)

    @never_raises
    def send_end(
        self, reason: str = "complete", t: float | None = None, *, flush_timeout: float = 2.0, **extra: Any
    ) -> bool:
        """End of the mission. Waits up to ``flush_timeout`` seconds until everything is written."""
        fields: dict[str, Any] = {"reason": str(reason)}
        if t is not None:
            fields["t"] = float(t)
        queued = self._send(END, fields | extra, {})
        if queued:
            self.flush(flush_timeout)
        return queued

    def _fail(self, what: str, e: Exception) -> bool:
        self._stats["send_errors"] += 1
        self.last_error = f"{what}: {type(e).__name__}: {e}"
        self._log(logging.WARNING, what, self.last_error)
        return False

    def _send(self, mtype: str, fields: dict, arrays: dict, drone_id: int = 0, encodings: dict | None = None) -> bool:
        """Queue a message. ``arrays`` must be copies already; ``fields`` become plain numbers and lists here, before
        the simulator can overwrite them."""
        if self._closed:
            return False
        item = _Outgoing(mtype, jsonable(fields), arrays, int(drone_id), encodings)
        with self._lock:
            if mtype in LATCHED_TYPES:
                key = (mtype, item.drone_id)
                self._latched = {k: v for k, v in self._latched.items() if k != key} | {key: item}
                if mtype == MISSION:
                    self._mission_id = str(item.fields["mission_id"])
            elif self._mission_id is not None:
                item.fields.setdefault("mission_id", self._mission_id)
            item.latched = self._latched
            self._queue.put(item)
        return True

    def _connect(self) -> bool:
        s = socket.socket(self._family, socket.SOCK_STREAM)
        try:
            s.settimeout(CONNECT_TIMEOUT)
            s.connect(self._sockaddr)
            if self._family != socket.AF_UNIX:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as e:
            s.close()
            self.last_error = f"connect: {e}"
            self._log(logging.INFO, "connect", f"GCS not reachable at {self.address_str} ({e}); retrying")
            return False
        with contextlib.suppress(OSError):  # macOS refuses a size over its limit, Linux takes what it can
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self._sndbuf)
        s.settimeout(self._send_timeout)
        self._sock = s
        self._stats["connects"] += 1
        self._log(logging.INFO, "connected", f"connected to GCS at {self.address_str}")
        return True

    def _disconnect(self, quiet: bool = False) -> None:
        s, self._sock = self._sock, None
        if s is None:
            return
        s.close()
        if not quiet:
            self._stats["disconnects"] += 1
            self._log(logging.INFO, "disconnect", f"lost the GCS link ({self.last_error})")

    def _write(self, item: _Outgoing) -> None:
        chunks = encode_frame(
            item.type,
            item.fields,
            item.arrays,
            seq=next(self._seq),
            drone_id=item.drone_id,
            sender=self.name,
            wall_time=time.time(),
            encodings=item.encodings,
        )
        sock = self._sock
        if sock is None:  # close() was faster
            raise OSError("not connected")
        flags = getattr(socket, "MSG_NOSIGNAL", 0)  # a lost link must not end a host program that dies on SIGPIPE
        for chunk in chunks:
            sock.sendall(chunk, flags)
        self._stats["sent"] += 1
        self._stats["sent_bytes"] += sum(map(len, chunks))
        self._stats[f"sent_{item.type}"] += 1

    def _handshake(self) -> None:
        """Say hello, then repeat the MISSION and ground truth that the next message in the queue was sent under. These
        need not be the newest: data of an earlier mission may still be waiting."""
        hello = {
            "name": self.name,
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "started": self._started,
        }
        self._write(_Outgoing(HELLO, hello))
        head = self._queue.peek()
        with self._lock:
            latched = self._latched if head is None else head.latched
        for item in latched.values():
            if item is head:  # it goes out from the queue
                continue
            try:
                self._write(item)
            except (TypeError, ValueError) as e:
                self._fail(f"encode {item.type}", e)

    def _run(self) -> None:
        backoff = self._reconnect_min
        while not self._stop.is_set():
            item = None
            try:
                if self._sock is None:
                    self._busy = True  # flush() must not take a link without its handshake for an idle one
                    if not self._connect():
                        self._stop.wait(backoff)
                        backoff = min(self._reconnect_max, backoff * 1.6)
                        continue
                    backoff = self._reconnect_min
                    self._handshake()
                    self._busy = False
                item = self._queue.take(timeout=0.1)
                if item is not None:
                    self._write(item)
            except OSError as e:
                self.last_error = f"send: {e}"
                if item is not None and item.type in CONTROL_TYPES:
                    self._queue.push_front(item)  # data may be lost with the link, these may not
                self._disconnect()
                self._stop.wait(self._reconnect_min)  # a station may accept and hang up at once, again and again
            except Exception as e:
                self._fail(f"encode {item.type if item else HELLO}", e)  # drop the message, keep the link
            finally:
                self._busy = False
                if item is not None:
                    self._queue.task_done()  # after push_front, so that pending() is never 0 in between
        self._disconnect(quiet=True)


def _remove_stale_socket(path: str) -> None:
    """Delete the socket file of a station that crashed. RuntimeError if the path is anything else."""
    if not os.path.exists(path):
        return
    if not stat.S_ISSOCK(os.stat(path).st_mode):
        raise RuntimeError(f"{path} exists and is not a socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        if probe.connect_ex(path) == 0:
            raise RuntimeError(f"another GCS is already listening at {path}")
    os.unlink(path)


class Receiver:
    """The station's end: listens, and reads any number of senders in a thread each.

    If the station falls behind, only the newest ``camera_queue`` camera frames are kept. ``record`` names a file that
    gets every frame that decodes, also those dropped later."""

    def __init__(self, address: str | None = None, *, camera_queue: int = 3, record: str | os.PathLike | None = None):
        self._family, self._sockaddr, self.address_str = parse_address(address or default_address())
        self._queue = BoundedMessageQueue({CAMERA: camera_queue}, default_limit=200_000)
        self._record = record
        self.recorder = None  # a LinkRecorder, set by start()
        self._listener: socket.socket | None = None
        self._unix_ino: int | None = None  # which file at the UNIX path is ours
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()  # for the connections and the counters
        self._conns: dict[int, socket.socket] = {}
        self._rate: collections.deque = collections.deque()  # (monotonic time, nbytes)
        self.counts: collections.Counter = collections.Counter()  # messages per type
        self.total_bytes = 0
        self.errors: list[str] = []

    def start(self) -> Receiver:
        """Listen on the address. RuntimeError if another station does."""
        if self._family == socket.AF_UNIX:
            _remove_stale_socket(self._sockaddr)
        s = socket.socket(self._family, socket.SOCK_STREAM)
        if self._family != socket.AF_UNIX:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(self._sockaddr)
        if self._family == socket.AF_UNIX:
            self._unix_ino = os.stat(self._sockaddr).st_ino
        s.listen(8)
        s.settimeout(0.25)
        self._listener = s
        if self._record is not None:  # only now: a station that cannot listen must not overwrite an old recording
            from .recording import LinkRecorder  # not at the top: the simulator loads this file, and that one is AGPL

            try:
                self.recorder = LinkRecorder(self._record)
            except OSError:
                self.close()
                raise
        self._start_thread(self._accept_loop, "drone_gcs-accept")
        return self

    def _start_thread(self, target: Callable, name: str, *args: Any) -> None:
        thread = threading.Thread(target=target, args=args, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def close(self) -> None:
        """Stop listening, close the connections and finish the recording."""
        self._stop.set()
        if self._listener is not None:
            self._listener.close()
        with self._lock:
            conns = list(self._conns.values())
        for conn in conns:
            with contextlib.suppress(OSError):  # its sender may have hung up
                conn.shutdown(socket.SHUT_RDWR)
        for thread in self._threads:
            thread.join(timeout=2.0)
        if self.recorder is not None:
            self.recorder.close()
        if self._unix_ino is not None:
            with contextlib.suppress(OSError):
                if os.stat(self._sockaddr).st_ino == self._unix_ino:  # a new station may have taken the path
                    os.unlink(self._sockaddr)

    def __enter__(self) -> Receiver:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def drain(self) -> list[Message]:
        """The messages that have arrived, in order, without waiting."""
        return self._queue.drain()

    @property
    def connected(self) -> bool:
        """At least one sender is connected."""
        with self._lock:
            return bool(self._conns)

    @property
    def dropped(self) -> dict[str, int]:
        """Messages per type that were dropped because the station fell behind."""
        return dict(self._queue.dropped)

    def rates(self, window: float = 2.0) -> tuple[float, float]:
        """Messages/s and bytes/s over the last ``window`` seconds."""
        now = time.monotonic()
        with self._lock:
            while self._rate and now - self._rate[0][0] > window:
                self._rate.popleft()
            return len(self._rate) / window, sum(nbytes for _, nbytes in self._rate) / window

    def _accept_loop(self) -> None:
        for cid in itertools.count(1):
            conn = self._accept()
            if conn is None:
                return
            conn.settimeout(0.5)
            with contextlib.suppress(OSError):  # as in Sender._connect
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_BUFFER)
            with self._lock:
                self._conns[cid] = conn
            self._start_thread(self._read_loop, f"drone_gcs-rx{cid}", conn, cid)
            log.info("sender connected (connection %d)", cid)

    def _accept(self) -> socket.socket | None:
        """The next connection; ``None`` when the receiver closes."""
        while not self._stop.is_set():
            try:
                return self._listener.accept()[0]
            except TimeoutError:
                continue
            except OSError:  # closed, or out of file descriptors
                self._stop.wait(0.05)
        return None

    def _recv_exact(self, conn: socket.socket, n: int) -> bytearray | None:
        """``n`` bytes, or ``None`` if the sender hung up before the first of them."""
        out = bytearray(n)
        view = memoryview(out)
        pos = 0
        while pos < n:
            if self._stop.is_set():
                raise ConnectionAbortedError("receiver closing")
            try:
                k = conn.recv_into(view[pos:])
            except TimeoutError:
                continue
            if k == 0:
                if pos == 0:
                    return None
                raise ConnectionError(f"connection closed mid-frame ({pos}/{n} bytes)")
            pos += k
        return out

    def _read_message(self, conn: socket.socket, cid: int) -> Message | None:
        """The next message, recorded and counted; ``None`` if the sender hung up."""
        prefix = self._recv_exact(conn, PREFIX_SIZE)
        if prefix is None:
            return None
        header_len, payload_len = parse_prefix(prefix)
        header = self._recv_exact(conn, header_len)
        payload = self._recv_exact(conn, payload_len)
        if header is None or payload is None:
            raise ConnectionError("connection closed mid-frame")
        msg = decode_message(header, payload)
        if self.recorder is not None:
            self.recorder.write(time.time(), cid, prefix, header, payload)
        msg.recv_time = time.monotonic()
        msg.conn_id = cid
        msg.nbytes = PREFIX_SIZE + header_len + payload_len
        with self._lock:
            self._rate.append((msg.recv_time, msg.nbytes))
            self.counts[msg.type] += 1
            self.total_bytes += msg.nbytes
        return msg

    def _read_loop(self, conn: socket.socket, cid: int) -> None:
        try:
            while not self._stop.is_set():
                msg = self._read_message(conn, cid)
                if msg is None:
                    break
                self._queue.put(msg)
        except ProtocolError as e:
            self.errors.append(f"connection {cid}: {e}")
            log.warning("protocol error on connection %d: %s (closing it)", cid, e)
        except OSError as e:
            if not self._stop.is_set():
                log.info("connection %d closed: %s", cid, e)
        except Exception as e:
            self.errors.append(f"connection {cid}: {type(e).__name__}: {e}")
            log.exception("reader %d crashed", cid)
        finally:
            with self._lock:
                self._conns.pop(cid, None)
            conn.close()
