"""A recorded link stream as the source of messages, in place of the live link."""

from __future__ import annotations

import collections
import os
import time
from pathlib import Path

from .protocol import Message
from .recording import read_recording


class ReplaySource:
    """Has the members of :class:`~drone_gcs.link.Receiver` that the station uses.

    With ``speed`` above 0 :meth:`drain` returns the messages that are due by then, as on a live link: 1 is real time,
    N is N times faster. With ``speed`` 0 the station takes them one by one with :meth:`next_message`.
    """

    def __init__(self, path: str | os.PathLike, speed: float = 0.0):
        self.path = Path(path)
        self.speed = float(speed)
        self.address_str = f"replay:{self.path.name}"
        self.counts: collections.Counter = collections.Counter()  # messages handed out, per type
        self.total_bytes = 0
        self.dropped: dict = {}  # always empty: a replay drops nothing
        self.errors: list[str] = []
        self.finished = False  # every message has been handed out
        self._messages = read_recording(self.path)
        self._next: Message | None = None
        self._t0: float | None = None  # time of the first drain()
        self._recent: collections.deque = collections.deque()  # (time, bytes) of the latest messages, for rates()

    def start(self) -> ReplaySource:
        """Open the recording. Raises OSError or ProtocolError for a bad file."""
        self._advance()
        return self

    def close(self) -> None:
        self._messages.close()

    def _advance(self) -> None:
        self._next = next(self._messages, None)
        self.finished = self._next is None

    @property
    def connected(self) -> bool:
        return not self.finished

    def rates(self, window: float = 2.0) -> tuple[float, float]:
        """Messages and bytes per second over the last ``window`` seconds."""
        now = time.monotonic()
        while self._recent and now - self._recent[0][0] > window:
            self._recent.popleft()
        return len(self._recent) / window, sum(nbytes for _, nbytes in self._recent) / window

    def next_message(self) -> Message | None:
        """The next message, or None after the last one."""
        msg = self._next
        if msg is None:
            return None
        self._advance()
        self.counts[msg.type] += 1
        self.total_bytes += msg.nbytes
        self._recent.append((time.monotonic(), msg.nbytes))
        return msg

    def drain(self) -> list[Message]:
        """The messages that are due by now. The clock starts at the first call."""
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        due = (now - self._t0) * self.speed  # seconds of the recording
        out = []
        while self._next is not None and self._next.recv_time <= due:
            out.append(self.next_message())
        return out
