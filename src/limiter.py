"""Cap on concurrent LLM calls, with a bounded, time-limited wait queue.

Answers run in worker threads (asyncio.to_thread), so a burst of questions
would otherwise fire that many LLM calls at once and burn the free-tier
quota. At most `max_concurrent` calls run together; the next `queue_limit`
callers wait (up to `queue_wait_s` seconds) for a free slot; anything beyond
that, or any wait that runs out, raises LLMBusy. answer_question treats a
failed LLM call as "use the best chunk verbatim", so a busy limiter degrades
to the extractive answer instead of a hang or an error.
"""
from __future__ import annotations

import threading
import time
from typing import Callable


class LLMBusy(Exception):
    """No LLM slot became free in time (or the wait queue is full)."""


class LLMLimiter:
    """Allow at most `max_concurrent` LLM calls at once.

    Extra callers wait in a queue of at most `queue_limit`, each for up to
    `queue_wait_s` seconds; beyond that LLMBusy is raised and the caller falls
    back to the verbatim chunk. Thread-safe (answers run in worker threads).
    """
    def __init__(
        self,
        max_concurrent: int = 4,
        queue_limit: int = 20,
        queue_wait_s: float = 25.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Validate and store the limits; `clock` is injectable so tests do not have to wait."""
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        if queue_limit < 0:
            raise ValueError("queue_limit must be at least 0")
        if queue_wait_s < 0:
            raise ValueError("queue_wait_s must be at least 0")
        self.max_concurrent = max_concurrent
        self.queue_limit = queue_limit
        self.queue_wait_s = queue_wait_s
        self._clock = clock
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0

    @property
    def active(self) -> int:
        """Number of LLM calls running now."""
        with self._cond:
            return self._active

    @property
    def waiting(self) -> int:
        """Number of callers waiting for a slot."""
        with self._cond:
            return self._waiting

    def is_saturated(self) -> bool:
        """True when a new call would have to wait for a slot."""
        with self._cond:
            return self._active >= self.max_concurrent

    def acquire(self) -> None:
        """Take a slot, waiting if necessary.

        Free slot: take it. Otherwise join the queue (raise LLMBusy when it is
        full) and wait for a slot to be released, raising LLMBusy at the deadline.
        The waiting counter is always decremented, even when the wait fails.
        """
        with self._cond:
            if self._active < self.max_concurrent:
                self._active += 1
                return
            if self._waiting >= self.queue_limit:
                raise LLMBusy("LLM queue is full")
            # The wait is bounded in time as well as in queue size, so a burst
            # degrades to the verbatim chunk instead of piling up behind a slow LLM.
            deadline = self._clock() + self.queue_wait_s
            self._waiting += 1
            try:
                while self._active >= self.max_concurrent:
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        raise LLMBusy("timed out waiting for a free LLM slot")
                    self._cond.wait(remaining)
                self._active += 1
            finally:
                self._waiting -= 1

    def release(self) -> None:
        """Give a slot back and wake one waiting caller."""
        with self._cond:
            # Never below zero, even if a slot is released twice.
            self._active = max(0, self._active - 1)
            self._cond.notify()

    def wrap(self, chat: Callable[[str], str]) -> Callable[[str], str]:
        """A chat(prompt) -> str that runs inside a slot."""

        def limited(prompt: str) -> str:
            """Run the wrapped chat call while holding a slot; the slot is always released."""
            self.acquire()
            try:
                return chat(prompt)
            finally:
                self.release()

        return limited
