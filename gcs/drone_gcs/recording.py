"""Save the frames a ground station receives, exactly as they came over the wire, and read them back.

A recording is ``b"DGCREC1\\n"``, then per frame the receive time (``time.time()``, float64), the connection id
(uint32) and the frame itself, all little endian. A name ending in ``.gz`` is compressed.
"""

from __future__ import annotations

import contextlib
import gzip
import logging
import os
import struct
import threading
from collections.abc import Iterator
from typing import IO

from .protocol import PREFIX_SIZE, Message, ProtocolError, decode_message, parse_prefix

log = logging.getLogger("drone_gcs.recording")

MAGIC = b"DGCREC1\n"
RECORD = struct.Struct("<dI")  # receive time, connection id


def _open(path: str | os.PathLike, mode: str) -> IO[bytes]:
    if str(path).endswith(".gz"):
        return gzip.open(path, mode, compresslevel=1)  # the fastest level, and camera frames still shrink a lot
    return open(path, mode)


class LinkRecorder:
    """Writes received frames to a file. Several threads may call :meth:`write`.

    If the disk is full the recording ends with an error in the log. Nothing is raised: the live link must go on."""

    def __init__(self, path: str | os.PathLike):
        self.path = path
        self.frames = 0
        self.nbytes = len(MAGIC)  # before compression
        self._lock = threading.Lock()
        self._file: IO[bytes] | None = _open(path, "wb")
        self._file.write(MAGIC)

    def write(self, recv_wall: float, conn_id: int, prefix: bytes, header: bytes, payload: bytes) -> None:
        """Append a frame that arrived at ``recv_wall`` (``time.time()``). Ignored once the recording has ended."""
        parts = (RECORD.pack(recv_wall, conn_id), prefix, header, payload)
        with self._lock:
            if self._file is None:
                return
            try:
                for part in parts:
                    self._file.write(part)
            except OSError as e:
                log.error("recording to %s stopped after %d frames: %s", self.path, self.frames, e)
                with contextlib.suppress(OSError):  # what is still buffered cannot be written either
                    self._file.close()
                self._file = None
                return
            self.frames += 1
            self.nbytes += sum(map(len, parts))

    def close(self) -> None:
        """Finish the file."""
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.close()
            except OSError as e:
                log.error("recording %s is incomplete: %s", self.path, e)
            self._file = None


def read_recording(path: str | os.PathLike, decode_jpeg: bool = True) -> Iterator[Message]:
    """The messages of a recording in file order, with ``recv_time`` in seconds since the first one.

    A record cut short at the end (the station was killed) gives a warning. ProtocolError if it is no recording."""
    with _open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ProtocolError(f"{path} is not a drone_gcs link recording (it does not start with {MAGIC!r})")
        start = None
        n = 0
        with contextlib.suppress(EOFError):  # raised by gzip if the compressed stream is cut short
            while True:
                head = f.read(RECORD.size + PREFIX_SIZE)
                if not head:
                    return  # the file ends after a complete record
                if len(head) < RECORD.size + PREFIX_SIZE:
                    break
                recv_wall, conn_id = RECORD.unpack_from(head)
                header_len, payload_len = parse_prefix(head[RECORD.size :])
                header = f.read(header_len)
                payload = bytearray(f.read(payload_len))  # so that the arrays are writable, as from the live link
                if len(header) < header_len or len(payload) < payload_len:
                    break
                msg = decode_message(header, payload, decode_jpeg=decode_jpeg)
                if start is None:
                    start = recv_wall
                msg.recv_time = recv_wall - start
                msg.conn_id = conn_id
                msg.nbytes = PREFIX_SIZE + header_len + payload_len
                n += 1
                yield msg
        log.warning("%s: the last record is cut short (was the station killed?); %d complete records read", path, n)
