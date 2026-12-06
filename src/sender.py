"""Sending replies within Telegram's 4096-character message limit.

Long answers are split at paragraph/sentence boundaries where possible and
hard-cut only when a stretch has no break. Every chunk is within the limit.
Chunks go out ~0.2 s apart so a multi-chunk answer doesn't trip Telegram's
flood control (~1 msg/s per chat).
"""
from __future__ import annotations

import asyncio

LIMIT = 4096
CHUNK_DELAY_SECONDS = 0.2
MAX_RETRY_AFTER_SECONDS = 30


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Cut a long reply into pieces that fit Telegram's message limit.

    Prefers to break at a paragraph, then a line, a sentence end, then a
    space; only a single over-long word is cut in the middle.
    """
    if not text or not text.strip():
        return []
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while len(rest) > limit:
        cut = -1
        for sep in ("\n\n", "\n", ". ", "! ", "? ", " "):
            idx = rest.rfind(sep, 0, limit - len(sep) + 1)
            if idx > 0:
                cut = idx + len(sep)
                break
        if cut <= 0 or cut > limit:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return [c for c in chunks if c]


def _flood_wait_seconds(err: BaseException) -> float | None:
    """Wait before retrying a Telegram flood error (RetryAfter), else None.

    Duck-typed on purpose: python-telegram-bot is an optional dependency
    here, so the code must not import telegram.error. RetryAfter carries a
    `retry_after` attribute (seconds).
    """
    retry_after = getattr(err, "retry_after", None)
    if retry_after is None:
        return None
    try:
        return min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None


async def send_reply(message, text: str, reply_markup=None) -> list[int]:
    """Send all chunks in order; returns the sent message ids.

    On failure the raised exception carries `.delivered` = how many chunks
    went out, so the caller knows whether the user already saw part of
    the answer.
    """
    chunks = split_message(text)
    if not chunks:
        raise ValueError("Nothing to send: empty reply")
    ids: list[int] = []
    last = len(chunks) - 1
    for i, chunk in enumerate(chunks):
        # Buttons go on the last chunk only, so they sit under the whole answer.
        kwargs = {"reply_markup": reply_markup} if reply_markup is not None and i == last else {}
        if i > 0:
            await asyncio.sleep(CHUNK_DELAY_SECONDS)
        try:
            sent = await message.reply_text(chunk, **kwargs)
        except Exception as err:
            wait = _flood_wait_seconds(err)
            if wait is not None:
                await asyncio.sleep(wait)
                try:
                    sent = await message.reply_text(chunk, **kwargs)
                except Exception as retry_err:
                    retry_err.delivered = len(ids)  # type: ignore[attr-defined]
                    raise
            else:
                err.delivered = len(ids)  # type: ignore[attr-defined]
                raise
        ids.append(sent.message_id)
    return ids
