"""Small in-memory answer cache: repeated questions answer instantly.

Keys are normalized (lowercased, whitespace-collapsed) so "What is X?" and
"what is  x?" hit the same entry. Entries expire after TTL; the cache is
bounded (oldest entries evicted first). Reloading the documents clears it,
since answers may have changed.
"""
from __future__ import annotations

import threading
import time
import unicodedata
from collections import OrderedDict


def normalize(question: str) -> str:
    """Cache key for a question: Unicode-normalised, lowercased, whitespace collapsed."""
    # NFKC folds full-width forms, so the same question in full-width
    # characters hits the same cache entry (retrieval normalizes too).
    return " ".join(unicodedata.normalize("NFKC", question or "").strip().lower().split())


class AnswerCache:
    """Small in-memory cache of finished answers.

    Keys are normalised questions (case and whitespace ignored). Entries expire
    after `ttl` seconds and the least recently used entry is dropped once
    `max_entries` is exceeded. A lock makes it safe to share between the
    worker threads that answer questions.
    """
    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 200):
        """Create an empty cache with the given lifetime (seconds) and size."""
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._store: OrderedDict[str, tuple[str, str, str | None, float]] = OrderedDict()
        # Answers run in worker threads, and with concurrent updates several
        # can touch the cache at once.
        self._lock = threading.Lock()

    def get(self, question: str) -> tuple[str, str, str | None] | None:
        """Returns (text, mode, source label) or None on a miss/expired."""
        key = normalize(question)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            text, mode, source, ts = entry
            if time.time() - ts > self.ttl:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return text, mode, source

    def peek(self, question: str) -> bool:
        """True when a fresh entry exists. Does not refresh its LRU position."""
        key = normalize(question)
        with self._lock:
            entry = self._store.get(key)
            return entry is not None and time.time() - entry[3] <= self.ttl

    def put(self, question: str, text: str, mode: str, source: str | None = None) -> None:
        """Store an answer (and make it the most recently used), evicting the oldest entries over the limit."""
        key = normalize(question)
        with self._lock:
            self._store[key] = (text, mode, source, time.time())
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Drop every cached answer (after documents change)."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        """Number of cached answers."""
        with self._lock:
            return len(self._store)
