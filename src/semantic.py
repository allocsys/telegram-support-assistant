"""Semantic answer cache: a paraphrase of an already answered question reuses that answer.

src/cache.py already answers the *same* question (ignoring case and spaces)
instantly. This adds the next step: "What are your hours?" and "When do you
open?" are different words, but the same question. A question's embedding
(src/embedding.py) is compared with the embeddings of recently answered
questions; when one is very close AND the documents retrieve the same best
chunk for both, the stored answer is returned without calling the LLM.

Safety rules:
- Only real LLM answers are stored (the caller decides), never fallbacks or errors.
- A near match must also share the best retrieved chunk, so a similar-sounding
  question about a different part of the documents does not reuse the answer.
- Entries expire (TTL), the cache is bounded, and it is cleared whenever the
  documents change.
- Vectors are unit length, so cosine similarity is a dot product (pure Python:
  a few hundred entries cost a few milliseconds).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class SemanticMatch:
    """The result of a lookup. `answer` is (text, mode, source) when an entry is
    close enough AND has the same best chunk, else None. `score` is the best
    similarity seen among entries with the same best chunk (0.0 if none), kept
    so the threshold can be tuned from the logs."""
    answer: tuple[str, str, str | None] | None
    score: float


class SemanticCache:
    """Bounded in-memory store of (question vector, best chunk id, answer).

    Thread-safe: answers run in worker threads. Entries older than `ttl`
    seconds are ignored and dropped; once `max_entries` is exceeded the oldest
    entry goes.
    """

    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 200, threshold: float = 0.90):
        """Create an empty cache. `threshold` is the minimum cosine similarity for a hit."""
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self.threshold = threshold
        self._entries: list[tuple[list[float], str, tuple[str, str, str | None], float]] = []
        self._lock = threading.Lock()

    def find(self, vector: list[float], top_id: str) -> SemanticMatch:
        """Best stored answer for a question with this vector and best chunk id."""
        now = time.time()
        best_score = 0.0
        best_answer = None
        with self._lock:
            self._entries = [e for e in self._entries if now - e[3] <= self.ttl]
            for stored_vector, stored_top, answer, _ in self._entries:
                if stored_top != top_id or len(stored_vector) != len(vector):
                    continue
                score = sum(a * b for a, b in zip(stored_vector, vector))
                if score > best_score:
                    best_score = score
                    best_answer = answer
        if best_answer is not None and best_score >= self.threshold:
            return SemanticMatch(best_answer, best_score)
        return SemanticMatch(None, best_score)

    def put(self, vector: list[float], top_id: str, text: str, mode: str, source: str | None = None) -> None:
        """Remember an answer. A near-identical earlier entry for the same chunk is replaced."""
        now = time.time()
        with self._lock:
            self._entries = [
                e for e in self._entries
                if not (e[1] == top_id and len(e[0]) == len(vector)
                        and sum(a * b for a, b in zip(e[0], vector)) >= 0.99)
            ]
            self._entries.append((vector, top_id, (text, mode, source), now))
            if len(self._entries) > self.max_entries:
                del self._entries[: len(self._entries) - self.max_entries]

    def clear(self) -> None:
        """Forget everything (after the documents change)."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        """Number of stored answers."""
        with self._lock:
            return len(self._entries)
