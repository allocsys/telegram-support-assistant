"""Live "working" signal in Telegram while an answer is being produced.

- start_typing: sends the "typing..." chat action right away and refreshes it
  every 4 s (Telegram clears it after ~5 s) until the returned task is
  cancelled.
- send_queued_note: a short "got it" message when the question has to wait
  for a free LLM slot, removed again once the answer is ready.
All helpers swallow Telegram errors: the signal must never break an answer.
"""
from __future__ import annotations

import asyncio
import logging

log = logging.getLogger(__name__)

TYPING_REFRESH_S = 4.0
QUEUED_NOTE = "Got it — answering shortly."


def topic_thread_id(message) -> int | None:
    """The topic's thread id when the message sits in a topic, else None.

    A plain reply thread (thread id set, is_topic_message false) is not a
    topic: Telegram rejects its id in chats without topics, and it must
    not split conversation memory either.
    """
    thread_id = getattr(message, "message_thread_id", None)
    if isinstance(thread_id, int) and thread_id and getattr(message, "is_topic_message", False) is True:
        return thread_id
    return None


def _topic_kwargs(message) -> dict:
    """Thread id for chat actions, only when the message sits in a topic.

    reply_text follows the topic by itself, but chat.send_action has no
    message to copy it from, so the indicator would show in the general
    chat.
    """
    thread_id = topic_thread_id(message)
    return {"message_thread_id": thread_id} if thread_id else {}


def start_typing(message, refresh_s: float = TYPING_REFRESH_S) -> asyncio.Task:
    """Show 'typing...' in the chat (in the message's topic, if any), refreshed every few seconds, until the returned task is stopped."""
    kwargs = _topic_kwargs(message)

    async def loop() -> None:
        """Send the typing action forever; a failed send is logged and the loop keeps going."""
        while True:
            try:
                await message.chat.send_action("typing", **kwargs)
            except Exception as exc:  # chat gone, flood limit, ...
                log.debug("typing action failed: %s", exc)
            # Telegram clears the indicator after about 5 s, so refresh sooner.
            await asyncio.sleep(refresh_s)

    return asyncio.create_task(loop())


async def stop_typing(task: asyncio.Task | None) -> None:
    """Cancel the typing task and wait for it to finish."""
    if task is None:
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):  # noqa: BLE001
        pass


async def send_queued_note(message, busy: bool):
    """Send the note when `busy`; returns the sent message (or None)."""
    if not busy:
        return None
    try:
        return await message.reply_text(QUEUED_NOTE)
    except Exception as exc:
        log.debug("queued note failed: %s", exc)
        return None


async def remove_note(note) -> None:
    """Delete the temporary 'answering shortly' note; failure is not important."""
    if note is None:
        return
    try:
        await note.delete()
    except Exception as exc:
        log.debug("could not remove queued note: %s", exc)
