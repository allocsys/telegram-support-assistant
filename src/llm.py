"""LLM cascade: Gemini free tier first, OpenAI as the last fallback.

Order: for each Gemini model (primary, then fallbacks) try every API key
before dropping to the next model, because free-tier quotas are tracked per
model AND per key/project. Each call starts on a different key (round-robin).
If every Gemini attempt fails, OpenAI (when configured) is tried last. If
that also fails the call raises, and answer.py falls back to the best chunk
verbatim.

Failure handling (modelled on the madmcp Gemini client):
- 429: that (model, key) pair cools down for the "retry in Ns" hint, or until
  midnight Pacific when the quota is a daily one.
- 503 / timeout: the whole model cools down (every key would hit the same
  overloaded model), so the remaining keys are skipped.
- 401/403/400 "API key not valid": the key is skipped on every model for
  10 minutes.
- 404: model ID retired, skip to the next model.
Cooldowns live in memory: the bot is one long-lived process.

The result is a plain `chat(prompt) -> str` callable, which is exactly what
answer.answer_question already accepts, so answer.py needs no changes.
Only the stdlib is used for the Gemini HTTP call (no new dependency).
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable

log = logging.getLogger(__name__)

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
BAD_KEY_COOLDOWN_S = 600
OVERLOADED_COOLDOWN_S = 60
TIMEOUT_COOLDOWN_S = 180
TRANSIENT_COOLDOWN_S = 20
DEFAULT_429_COOLDOWN_S = 60
MAX_COOLDOWN_S = 3600


class GeminiError(Exception):
    """A failed Gemini call. The flags tell the cascade how to react: `status`
    is the HTTP code, `timed_out` / `transient` mark retryable problems and
    `empty_reply` means the model answered with no text.
    """
    def __init__(self, message: str, *, status: int | None = None, timed_out: bool = False,
                 transient: bool = False, empty_reply: bool = False):
        """Store the status and the flags that describe the failure."""
        super().__init__(message)
        self.status = status
        self.timed_out = timed_out
        self.transient = transient
        self.empty_reply = empty_reply


class Cooldowns:
    """In-memory (name, namespace) -> expiry. Thread-safe: answers run in threads."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        """Create an empty table; `clock` is injectable for tests."""
        self._clock = clock
        self._until: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def is_cooling(self, name: str, ns: str = "") -> bool:
        """True while (ns, name) is cooling down; an expired entry is removed."""
        with self._lock:
            t = self._until.get((ns, name))
            if t is None:
                return False
            if self._clock() >= t:
                del self._until[(ns, name)]
                return False
            return True

    def set(self, name: str, seconds: float, ns: str = "") -> None:
        """Mark (ns, name) as unusable for the next `seconds`."""
        with self._lock:
            self._until[(ns, name)] = self._clock() + seconds


def parse_retry_delay_seconds(message: str) -> int:
    """Seconds from a 429 body: "Please retry in 34.5s" or "retryDelay": "34s"."""
    text = str(message or "")
    m = re.search(r"retry in ([\d.]+)\s*s", text, re.I) or re.search(r'retryDelay"?\s*:\s*"?([\d.]+)s', text, re.I)
    try:
        secs = int(-(-float(m.group(1)) // 1)) if m else DEFAULT_429_COOLDOWN_S
    except ValueError:
        secs = DEFAULT_429_COOLDOWN_S
    return min(max(secs, 5), MAX_COOLDOWN_S)


def is_daily_quota_error(message: str) -> bool:
    """Google marks daily buckets in the quota ID (e.g. ...PerDay...). Their short
    "retry in Ns" hint is misleading: the real reset is midnight Pacific."""
    return bool(re.search(r"PerDay|per day|daily", str(message or ""), re.I))


def daily_quota_cooldown_seconds(now: datetime | None = None) -> int:
    """Seconds until the Gemini daily quota resets (midnight Pacific time) plus a
    small margin, at least 60. Used to stop hammering a model whose daily
    free quota is used up.
    """
    now = now or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        local = now.astimezone(ZoneInfo("America/Los_Angeles"))
    except Exception:  # no tz database installed: approximate with UTC-8
        local = now.astimezone(timezone(timedelta(hours=-8)))
    since_midnight = local.hour * 3600 + local.minute * 60 + local.second
    return max(86400 - since_midnight + 30, 60)


def is_bad_key_error(err: GeminiError) -> bool:
    """True for errors that mean the API key itself is wrong or expired (401, 403, or 400 with an 'invalid key' message)."""
    if err.status in (401, 403):
        return True
    return err.status == 400 and bool(
        re.search(r"API key not valid|API_KEY_INVALID|API key expired", str(err), re.I)
    )


def _key_id(api_key: str) -> str:
    """A short stable id for an API key (hash prefix), so the key itself is never logged or stored."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:12]


def _urllib_post(url: str, headers: dict, body: str, timeout: float) -> tuple[int, str]:
    """POST with the standard library and return (status, body); an HTTP error status is returned, not raised."""
    req = urllib.request.Request(url, data=body.encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def _call_gemini_once(http_post, api_key: str, model: str, prompt: str, *,
                      temperature: float, max_output_tokens: int, timeout_s: float,
                      image: tuple[str, bytes] | None = None) -> str:
    """Make one generateContent call to one model with one key and return its text.

    An optional (mime type, bytes) image is sent before the prompt (used by
    OCR). Every failure becomes a GeminiError that says what kind it was, so
    the caller can decide whether to rotate the key, switch model or wait.
    """
    parts: list[dict] = []
    if image is not None:  # (mime type, bytes): the image goes before the instruction
        parts.append({"inlineData": {"mimeType": image[0], "data": base64.b64encode(image[1]).decode()}})
    parts.append({"text": prompt})
    body = json.dumps({
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
    })
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    try:
        status, raw = http_post(f"{GEMINI_API}/models/{model}:generateContent", headers, body, timeout_s)
    except (TimeoutError, socket.timeout) as exc:
        raise GeminiError(f"Gemini request timed out after {timeout_s}s (model: {model})",
                          timed_out=True, transient=True) from exc
    except OSError as exc:  # URLError and friends
        reason = getattr(exc, "reason", None)
        timed_out = isinstance(reason, (TimeoutError, socket.timeout))
        raise GeminiError(f"Gemini network error (model: {model}): {exc}",
                          timed_out=timed_out, transient=True) from exc
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        data = None
    if not 200 <= status < 300:
        msg = (data or {}).get("error", {}).get("message") if isinstance(data, dict) else None
        raise GeminiError(f"Gemini API error ({status}): {msg or raw or status}", status=status)
    candidates = (data or {}).get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise GeminiError(
            f"Gemini returned no text (finishReason: {candidates[0].get('finishReason', 'unknown')}, model: {model})",
            empty_reply=True,
        )
    return text


def make_cascade_chat(
    *,
    gemini_keys: list[str],
    gemini_models: list[str],
    openai_chat: Callable[[str], str] | None = None,
    http_post=_urllib_post,
    cooldowns: Cooldowns | None = None,
    clock: Callable[[], float] = time.monotonic,
    timeout_s: float = 20.0,
    budget_s: float = 60.0,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,  # headroom: thinking models spend output budget on reasoning
) -> Callable[[str], str]:
    """Build the `chat(prompt)` function used for all answers.

    Order: for each Gemini model, try each key (starting at a rotating
    position so load is spread); then OpenAI as a last resort. Failures are
    remembered as cooldowns so the next call skips them: a bad key is skipped
    for a long time, a rate-limited key/model until its retry delay, an
    overloaded or slow model briefly. Everything runs inside one time budget.
    Image requests (OCR) never fall back to OpenAI, which is text-only here.
    """
    cooldowns = cooldowns or Cooldowns(clock)
    rotation = {"n": 0}
    rotation_lock = threading.Lock()
    # chat() takes per-call overrides under the same names, so keep the defaults.
    default_max_output_tokens = max_output_tokens
    default_timeout_s = timeout_s

    def chat(prompt: str, *, image: tuple[str, bytes] | None = None,
             max_output_tokens: int | None = None, timeout_s: float | None = None) -> str:
        """One call through the cascade; per-call overrides are for OCR (image, larger output, longer timeout)."""
        # Optional per-call overrides; `image` is (mime type, bytes) for OCR.
        # Images are Gemini-only: the OpenAI fallback below is text-only.
        out_tokens = max_output_tokens or default_max_output_tokens
        call_timeout = timeout_s or default_timeout_s
        deadline = clock() + budget_s
        last_err: Exception | None = None
        if gemini_keys:
            with rotation_lock:
                start_key = rotation["n"] % len(gemini_keys)
                rotation["n"] += 1
            for model in gemini_models:
                if cooldowns.is_cooling(model, "model"):
                    continue
                budget_left = True
                for k in range(len(gemini_keys)):
                    if clock() >= deadline:
                        budget_left = False
                        break
                    key_index = (start_key + k) % len(gemini_keys)
                    api_key = gemini_keys[key_index]
                    bad_id = _key_id(api_key)
                    ns = f"key{key_index}"
                    if cooldowns.is_cooling(bad_id, "badkey") or cooldowns.is_cooling(model, ns):
                        continue
                    started = clock()
                    try:
                        return _call_gemini_once(
                            http_post, api_key, model, prompt, temperature=temperature,
                            max_output_tokens=out_tokens, timeout_s=call_timeout, image=image,
                        )
                    except GeminiError as err:
                        last_err = err
                        what = ("timeout" if err.timed_out else f"http {err.status}" if err.status
                                else "empty" if err.empty_reply else "network")
                        log.warning("[llm] gemini model=%s key=#%d %s after %.0fms",
                                    model, key_index, what, (clock() - started) * 1000)
                        if is_bad_key_error(err):
                            cooldowns.set(bad_id, BAD_KEY_COOLDOWN_S, "badkey")
                            continue
                        if err.status == 429:
                            secs = (daily_quota_cooldown_seconds() if is_daily_quota_error(str(err))
                                    else parse_retry_delay_seconds(str(err)))
                            cooldowns.set(model, secs, ns)
                            continue
                        if err.status == 503 or err.timed_out:
                            cooldowns.set(model, TIMEOUT_COOLDOWN_S if err.timed_out else OVERLOADED_COOLDOWN_S, "model")
                            break  # every key would hit the same overloaded model
                        if err.transient:
                            cooldowns.set(model, TRANSIENT_COOLDOWN_S, ns)
                            continue
                        break  # 404 (retired model), empty reply, other 4xx/5xx: next model
                if not budget_left:
                    break
        if openai_chat is not None and image is None:
            try:
                return openai_chat(prompt)
            except Exception as err:  # noqa: BLE001 - last resort, report below
                last_err = err
        raise RuntimeError(f"All LLM providers failed: {last_err or 'none configured'}")

    return chat


def build_chat(config) -> Callable[[str], str] | None:
    """The cascade chat for this config, or None when no Gemini key is set
    (answer.py then keeps its original OpenAI-only behaviour)."""
    if not config.gemini_keys:
        return None
    openai_chat = None
    if config.openai_api_key:
        holder: dict = {}

        def openai_chat(prompt: str) -> str:
            if "client" not in holder:
                from .answer import make_chat

                holder["client"] = make_chat(
                    config.openai_model, config.openai_api_key, config.openai_max_retries
                )
            msg = holder["client"].invoke(prompt)
            return msg.content if isinstance(msg.content, str) else str(msg.content)

    return make_cascade_chat(
        gemini_keys=config.gemini_keys,
        gemini_models=config.gemini_models,
        openai_chat=openai_chat,
    )
