# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The bounded queue between a thread that must not wait and one that works on the messages."""

from __future__ import annotations

import collections
import itertools
import threading
from typing import Any

from .protocol import CAMERA, CONTROL_TYPES, SCAN, TELEMETRY

DROP_ORDER = (CAMERA, SCAN, TELEMETRY)  # what goes first when the queue holds more than max_bytes


class BoundedMessageQueue:
    """First in, first out, for items with ``.type`` and ``.nbytes``. A type over its limit loses its oldest item.

    CONTROL_TYPES are never dropped. An item from ``take`` counts as pending until ``task_done``: whoever waits for the
    queue to empty also waits for the item that is being written."""

    def __init__(self, limits: dict[str, int] | None = None, default_limit: int = 1024, max_bytes: int | None = None):
        self.limits = limits or {}
        self.default_limit = default_limit
        self.max_bytes = max_bytes
        self.nbytes = 0
        self.dropped: collections.Counter = collections.Counter()
        self._queues: dict[str, collections.deque] = collections.defaultdict(collections.deque)  # (position, item)
        self._back = itertools.count()
        self._front = itertools.count(-1, -1)
        self._unfinished = 0
        self._cond = threading.Condition()

    def __len__(self) -> int:
        with self._cond:
            return sum(map(len, self._queues.values()))

    def put(self, item: Any) -> None:
        """Append ``item`` and drop what is too much."""
        with self._cond:
            queue = self._queues[item.type]
            queue.append((next(self._back), item))
            self.nbytes += item.nbytes
            if item.type not in CONTROL_TYPES and len(queue) > self.limits.get(item.type, self.default_limit):
                self._drop_oldest(item.type)
            while self.max_bytes is not None and self.nbytes > self.max_bytes:
                victim = next((t for t in DROP_ORDER if self._queues[t]), None)
                if victim is None or (victim == item.type and len(queue) == 1):  # never the item that just came
                    break
                self._drop_oldest(victim)
            self._cond.notify_all()

    def push_front(self, item: Any) -> None:
        """Put ``item`` ahead of everything else, to try it again."""
        with self._cond:
            self._queues[item.type].appendleft((next(self._front), item))
            self.nbytes += item.nbytes
            self._cond.notify_all()

    def peek(self) -> Any:
        """The item that comes next, or ``None``."""
        with self._cond:
            queue = self._next_queue()
            return queue[0][1] if queue else None

    def take(self, timeout: float) -> Any:
        """The next item, or ``None`` after ``timeout`` seconds or a :meth:`wake`. Call :meth:`task_done` after it."""
        with self._cond:
            queue = self._next_queue()
            if queue is None:
                self._cond.wait(timeout)
                queue = self._next_queue()
            if queue is None:
                return None
            self._unfinished += 1
            return self._pop(queue)

    def task_done(self) -> None:
        """The item from :meth:`take` is dealt with."""
        with self._cond:
            self._unfinished -= 1

    def pending(self) -> int:
        """Items in the queue, plus those taken and not done."""
        with self._cond:
            return len(self) + self._unfinished

    def drain(self) -> list:
        """Everything in the queue, without waiting."""
        items = []
        with self._cond:
            while (queue := self._next_queue()) is not None:
                items.append(self._pop(queue))
        return items

    def wake(self) -> None:
        """End the wait of a thread in :meth:`take`."""
        with self._cond:
            self._cond.notify_all()

    def _next_queue(self) -> collections.deque | None:
        return min((q for q in self._queues.values() if q), key=lambda q: q[0][0], default=None)

    def _pop(self, queue: collections.deque) -> Any:
        _, item = queue.popleft()
        self.nbytes -= item.nbytes
        return item

    def _drop_oldest(self, mtype: str) -> None:
        self._pop(self._queues[mtype])
        self.dropped[mtype] += 1
