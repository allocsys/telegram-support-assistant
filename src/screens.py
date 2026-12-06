"""A tiny in-memory cache for rendered menu screens (stdlib only).

A screen is the text plus the keyboard rows. Building one is cheap, but the
question list is a scan over every chunk, so screens are built once and then
reused until the documents change. The cache is keyed by a caller-supplied
`version` (it changes when the documents are re-indexed) and can also be
cleared outright (after /reload, an upload or a delete).
"""
from __future__ import annotations

from typing import Any, Callable, Hashable


class ScreenCache:
    """key -> built value, dropped whenever the version changes or clear() runs."""

    def __init__(self) -> None:
        self._data: dict[Hashable, Any] = {}
        self._version: Hashable = None
        self.hits = 0
        self.builds = 0

    def get(self, key: Hashable, version: Hashable, build: Callable[[], Any]) -> Any:
        """The cached value for `key`, building it with `build()` on a miss."""
        if version != self._version:
            self._data.clear()
            self._version = version
        if key in self._data:
            self.hits += 1
            return self._data[key]
        value = build()
        self.builds += 1
        self._data[key] = value
        return value

    def clear(self) -> None:
        """Forget every cached screen."""
        self._data.clear()
