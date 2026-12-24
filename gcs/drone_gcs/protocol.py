# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Wire format of the link: how a message becomes bytes and back. PROTOCOL.md describes it, and every message type.

A frame is a 16-byte prefix (magic, header length, payload length), a JSON header and the raw arrays. The header names
the dtype and shape of each array, so the two ends may run different versions of numpy.
"""

from __future__ import annotations

import io
import json
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PROTOCOL_NAME = "drone_gcs"
PROTOCOL_VERSION = 1
MAGIC = b"DGC1"
PREFIX = struct.Struct("<4sIQ")
PREFIX_SIZE = PREFIX.size
ALIGN = 8  # every array starts at a multiple of this many bytes
MAX_HEADER_BYTES = 8 << 20
MAX_PAYLOAD_BYTES = 1 << 30

HELLO = "HELLO"
MISSION = "MISSION"
TELEMETRY = "TELEMETRY"
SCAN = "SCAN"
CAMERA = "CAMERA"
GT_OBJECTS = "GT_OBJECTS"
GT_TERRAIN = "GT_TERRAIN"
END = "END"

LATCHED_TYPES = frozenset({MISSION, GT_OBJECTS, GT_TERRAIN})  # sent again to every station that connects
CONTROL_TYPES = LATCHED_TYPES | {HELLO, END}  # never dropped by a full queue


class ProtocolError(ValueError):
    """A frame or message that does not follow the protocol."""


def jsonable(obj: Any) -> Any:
    """``obj`` in plain JSON types: arrays and tensors become lists, NaN and inf become ``None``."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):  # numpy and torch
        return jsonable(obj.tolist())
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def is_proxy_array(x: Any) -> bool:
    """Whether ``x`` is an Isaac Lab ``ProxyArray``. Asks the class: the object itself forwards unknown attributes to
    its torch tensor, and warns about it once."""
    return hasattr(type(x), "torch") and hasattr(type(x), "warp")


def to_numpy(x: Any) -> np.ndarray:
    """An array from numpy, lists, torch, warp or an Isaac Lab ``ProxyArray``, without importing any of them."""
    if isinstance(x, np.ndarray):
        return x
    if is_proxy_array(x) or (hasattr(x, "torch") and not hasattr(x, "detach")):
        x = x.torch
    if hasattr(x, "detach"):  # torch
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):  # warp
        return x.numpy()
    return np.asarray(x)


def jpeg_encode(rgb: np.ndarray, quality: int = 90) -> bytes | None:
    """JPEG bytes of an RGB image (H, W, 3) uint8, or ``None`` if neither OpenCV nor Pillow is installed."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3:
        raise ProtocolError("JPEG encoding needs a uint8 (H, W, 3) image")
    try:
        import cv2

        _, data = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return data.tobytes()
    except ImportError:
        pass
    try:
        from PIL import Image
    except ImportError:
        return None
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
    return out.getvalue()


def jpeg_decode(data: bytes) -> np.ndarray:
    """RGB image (H, W, 3) uint8 from JPEG bytes."""
    try:
        import cv2
    except ImportError:
        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(data)))
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ProtocolError("corrupt JPEG buffer")
    return np.ascontiguousarray(bgr[..., ::-1])


@dataclass
class Message:
    """A decoded message."""

    type: str
    fields: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)
    seq: int = 0
    drone_id: int = 0
    sender: str = ""
    wall_time: float = 0.0  # time.time() of the sender
    recv_time: float = 0.0  # time.monotonic() of the receiver, or seconds since the start of a recording
    conn_id: int = 0
    nbytes: int = 0

    @property
    def t(self) -> float | None:
        """Simulation time [s], if the message has one."""
        t = self.fields.get("t")
        return None if t is None else float(t)


def encode_frame(
    msg_type: str,
    fields: dict | None = None,
    arrays: dict | None = None,
    *,
    seq: int = 0,
    drone_id: int = 0,
    sender: str = "",
    wall_time: float = 0.0,
    encodings: dict | None = None,
    jpeg_quality: int = 90,
) -> list:
    """One message as a list of byte chunks, to be sent in order. ``encodings`` may ask for "jpeg" per array; without a
    JPEG encoder that array is sent raw."""
    buffers: list[dict] = []
    chunks: list = []
    offset = 0
    for name, a in (arrays or {}).items():
        encoding = (encodings or {}).get(name, "raw")
        if encoding not in ("raw", "jpeg"):
            raise ProtocolError(f"unknown encoding {encoding!r}")
        data = jpeg_encode(a, jpeg_quality) if encoding == "jpeg" else None
        if data is None:
            encoding = "raw"
            if a.dtype.kind not in "biuf":
                raise ProtocolError(f"unsupported dtype {a.dtype} (only bool, int, uint and float arrays are sent)")
            a = a.astype(a.dtype.newbyteorder("<"), order="C", copy=False)
            data = memoryview(a.reshape(-1).view(np.uint8))
        padding = -offset % ALIGN
        offset += padding
        buffers.append(
            {
                "name": name,
                "dtype": a.dtype.str,
                "shape": list(a.shape),
                "offset": offset,
                "nbytes": len(data),
                "encoding": encoding,
            }
        )
        if padding:
            chunks.append(b"\0" * padding)
        chunks.append(data)
        offset += len(data)
    header = {
        "proto": PROTOCOL_NAME,
        "v": PROTOCOL_VERSION,
        "type": msg_type,
        "seq": seq,
        "drone_id": drone_id,
        "sender": sender,
        "wall_time": wall_time,
        "fields": jsonable(fields or {}),
        "buffers": buffers,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(f"header too large ({len(header_bytes)} bytes): send big arrays as buffers, not fields")
    if offset > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"payload too large ({offset} bytes)")
    return [PREFIX.pack(MAGIC, len(header_bytes), offset), header_bytes, *chunks]


def encode_bytes(msg_type: str, fields: dict | None = None, arrays: dict | None = None, **kw: Any) -> bytes:
    """:func:`encode_frame` in one piece."""
    return b"".join(encode_frame(msg_type, fields, arrays, **kw))


def parse_prefix(prefix: bytes | bytearray) -> tuple[int, int]:
    """Header and payload length from the first 16 bytes of a frame."""
    if len(prefix) != PREFIX_SIZE:
        raise ProtocolError("short prefix")
    magic, header_len, payload_len = PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r} (not a drone_gcs stream?)")
    if header_len > MAX_HEADER_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"frame too large (header {header_len} B, payload {payload_len} B)")
    return header_len, payload_len


def _decode_buffer(meta: dict, payload: memoryview, decode_jpeg: bool) -> tuple[str, np.ndarray]:
    try:
        name = str(meta["name"])
        offset, nbytes = int(meta["offset"]), int(meta["nbytes"])
        shape = tuple(int(n) for n in meta["shape"])
        dtype = np.dtype(meta["dtype"])
        encoding = meta.get("encoding", "raw")
    except (KeyError, TypeError, ValueError) as e:
        raise ProtocolError(f"bad buffer description {meta!r}: {e}") from e
    if offset < 0 or nbytes < 0 or offset + nbytes > len(payload):
        raise ProtocolError(f"buffer {name!r} outside the payload")
    if dtype.kind not in "biuf":
        raise ProtocolError(f"buffer {name!r}: unsupported dtype {dtype}")
    data = payload[offset : offset + nbytes]
    if encoding == "raw":
        if math.prod(shape) * dtype.itemsize != nbytes:
            raise ProtocolError(f"buffer {name!r}: {nbytes} bytes do not match shape {shape} x {dtype}")
        return name, np.frombuffer(data, dtype=dtype).reshape(shape)
    if encoding == "jpeg":
        return name, jpeg_decode(data) if decode_jpeg else np.frombuffer(data, dtype=np.uint8)
    raise ProtocolError(f"buffer {name!r}: unknown encoding {encoding!r}")


def decode_message(header_bytes: bytes | bytearray, payload: bytes | bytearray, *, decode_jpeg: bool = True) -> Message:
    """The message of a frame. Raw arrays are views of ``payload``, so they are writable if it is a bytearray."""
    try:
        header = json.loads(header_bytes)
    except ValueError as e:
        raise ProtocolError(f"bad header: {e}") from e
    if not isinstance(header, dict) or header.get("proto") != PROTOCOL_NAME:
        raise ProtocolError("not a drone_gcs header")
    if header.get("v") != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {header.get('v')} != {PROTOCOL_VERSION}")
    fields = header.get("fields") or {}
    if not isinstance(fields, dict):
        raise ProtocolError("fields must be a JSON object")
    view = memoryview(payload)
    return Message(
        type=str(header.get("type", "")),
        fields=fields,
        arrays=dict(_decode_buffer(meta, view, decode_jpeg) for meta in header.get("buffers", [])),
        seq=int(header.get("seq", 0)),
        drone_id=int(header.get("drone_id", 0)),
        sender=str(header.get("sender", "")),
        wall_time=float(header.get("wall_time") or 0.0),
    )


def decode_bytes(frame: bytes, **kw: Any) -> Message:
    """The message of one complete frame, the inverse of :func:`encode_bytes`."""
    header_len, payload_len = parse_prefix(frame[:PREFIX_SIZE])
    if len(frame) != PREFIX_SIZE + header_len + payload_len:
        raise ProtocolError("frame length does not match its prefix")
    payload_start = PREFIX_SIZE + header_len
    msg = decode_message(frame[PREFIX_SIZE:payload_start], bytearray(frame[payload_start:]), **kw)
    msg.nbytes = len(frame)
    return msg
