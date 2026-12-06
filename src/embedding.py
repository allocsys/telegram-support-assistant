"""Gemini text embeddings, used only by the semantic answer cache (src/semantic.py).

One call = one short question turned into a unit-length vector. This is a
different Gemini endpoint (embedContent) and model (gemini-embedding-001) from
the answering models, so it does not add load to them, and a short question
costs almost nothing.

It can never block or break an answer: every failure (no network, a 429, a
timeout, an unexpected reply) makes embed() return None, and the caller then
skips the semantic cache and answers the normal way. After a failure the
embedder pauses for a while so a broken or rate-limited endpoint is not hit on
every question.

Only the standard library is used (same HTTP helper as the answering cascade).
"""
from __future__ import annotations

import json
import logging
import math
import re
import socket
import threading
import time
from typing import Callable

from .llm import (
    GEMINI_API,
    GeminiError,
    _urllib_post,
    daily_quota_cooldown_seconds,
    is_daily_quota_error,
    parse_retry_delay_seconds,
)

log = logging.getLogger(__name__)

EMBED_DIMENSIONS = 768  # the model's default is 3072; 768 is plenty for short questions
EMBED_TIMEOUT_S = 3.0  # a slow embedding must not delay the answer
PAUSE_AFTER_FAILURE_S = 30
MAX_PAUSE_S = 3600


def _unit(values: list[float]) -> list[float] | None:
    """Scale a vector to length 1 (cosine similarity is then a plain dot product); None for an empty or zero vector."""
    norm = math.sqrt(sum(v * v for v in values))
    if not values or norm == 0:
        return None
    return [v / norm for v in values]


def _embed_once(http_post, api_key: str, model: str, text: str, *, minimal: bool, timeout_s: float) -> list[float]:
    """One embedContent call with one key. Raises GeminiError on any failure.

    `minimal` sends only the text (no task type or reduced dimensions), the
    fallback when the API rejects those optional fields.
    """
    payload: dict = {"model": f"models/{model}", "content": {"parts": [{"text": text}]}}
    if not minimal:
        payload["taskType"] = "SEMANTIC_SIMILARITY"
        payload["outputDimensionality"] = EMBED_DIMENSIONS
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    try:
        status, raw = http_post(f"{GEMINI_API}/models/{model}:embedContent", headers, json.dumps(payload), timeout_s)
    except (TimeoutError, socket.timeout) as exc:
        raise GeminiError(f"embedding timed out after {timeout_s}s", timed_out=True, transient=True) from exc
    except OSError as exc:
        raise GeminiError(f"embedding network error: {exc}", transient=True) from exc
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        data = None
    if not 200 <= status < 300:
        msg = (data or {}).get("error", {}).get("message") if isinstance(data, dict) else None
        raise GeminiError(f"embedding API error ({status}): {msg or raw or status}", status=status)
    values = ((data or {}).get("embedding") or {}).get("values") if isinstance(data, dict) else None
    if not isinstance(values, list) or not values:
        raise GeminiError("embedding reply had no values", empty_reply=True)
    return [float(v) for v in values]


def make_embedder(
    *,
    gemini_keys: list[str],
    model: str = "gemini-embedding-001",
    http_post=_urllib_post,
    clock: Callable[[], float] = time.monotonic,
    timeout_s: float = EMBED_TIMEOUT_S,
) -> Callable[[str], list[float] | None]:
    """Build `embed(text) -> unit vector | None`.

    Keys are used round-robin; a failed call tries one more key, then gives up.
    After giving up the embedder pauses (30 s, or until the retry hint / the
    daily reset for a 429) and returns None without calling Google.
    """
    state = {"n": 0, "paused_until": 0.0, "minimal": False}
    lock = threading.Lock()

    def pause(seconds: float) -> None:
        """Stop calling the endpoint for `seconds`."""
        with lock:
            state["paused_until"] = clock() + min(max(seconds, 1), MAX_PAUSE_S)

    def embed(text: str) -> list[float] | None:
        """Embed one question, or None when it cannot be done right now (never raises)."""
        text = (text or "").strip()
        if not text or not gemini_keys:
            return None
        with lock:
            if clock() < state["paused_until"]:
                return None
            start = state["n"] % len(gemini_keys)
            state["n"] += 1
        last_err: GeminiError | None = None
        for k in range(min(2, len(gemini_keys))):
            api_key = gemini_keys[(start + k) % len(gemini_keys)]
            for _ in range(2):  # a second pass only after switching to the minimal body
                with lock:
                    minimal = state["minimal"]
                try:
                    vector = _unit(_embed_once(http_post, api_key, model, text, minimal=minimal, timeout_s=timeout_s))
                except GeminiError as err:
                    last_err = err
                    if err.status == 400 and not minimal and re.search(
                        r"taskType|outputDimensionality|Unknown name|Invalid JSON", str(err), re.I
                    ):
                        with lock:
                            state["minimal"] = True
                        continue  # retry this key with the plain body
                    break
                except Exception as err:  # noqa: BLE001 - an embedding must never break an answer
                    last_err = GeminiError(f"embedding failed: {err}")
                    break
                if vector is not None:
                    return vector
                last_err = GeminiError("embedding was an empty vector", empty_reply=True)
                break
            if last_err is not None and last_err.status == 429:
                continue  # another key (another project) may still have quota
            if last_err is not None and (last_err.timed_out or last_err.status == 503):
                break  # the endpoint itself is slow: a second key will not help
        if last_err is not None:
            if last_err.status == 429:
                seconds = (
                    daily_quota_cooldown_seconds() if is_daily_quota_error(str(last_err))
                    else parse_retry_delay_seconds(str(last_err))
                )
            else:
                seconds = PAUSE_AFTER_FAILURE_S
            log.warning("[semantic] embedding unavailable for %ds: %s", seconds, last_err)
            pause(seconds)
        return None

    return embed
