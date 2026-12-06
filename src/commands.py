"""Admin gating, group addressing rules, and /stats formatting.

Admin is closed by default: with no ADMIN_IDS configured, nobody is admin.
In groups the bot only answers when mentioned (@bot) or replied to, so it
does not talk over every conversation.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone


def is_admin(admin_ids: set[int], user_id: int | None) -> bool:
    """True when the user's id is in ADMIN_IDS; an unknown user (None) is never an admin."""
    if user_id is None:
        return False
    return user_id in admin_ids


def _mention_pattern(bot_username: str) -> re.Pattern:
    """Regex matching @bot_username, case-insensitively, but not a longer name like @bot_username2."""
    # Word boundary after the name, so @mybot doesn't match @mybot2.
    return re.compile(rf"@{re.escape(bot_username)}(?![A-Za-z0-9_])", re.IGNORECASE)


def is_addressed_to_bot(*, chat_type: str, text: str, bot_username: str | None, is_reply_to_bot: bool) -> bool:
    """DMs always count; groups need an @mention of the bot or a reply to it."""
    if chat_type == "private":
        return True
    if is_reply_to_bot:
        return True
    if bot_username and _mention_pattern(bot_username).search(text or ""):
        return True
    return False


def is_open_group_message(*, chat_type: str, text: str, group_mode: str) -> bool:
    """GROUP_MODE widens what the bot answers in groups beyond @mentions and
    replies: 'questions' (the default) = any message containing a '?', 'all' =
    every text message. 'mention' widens nothing. DMs never need it."""
    if chat_type == "private":
        return False
    if group_mode == "all":
        return True
    if group_mode == "questions":
        return any(ch in (text or "") for ch in "?？؟")
    return False


def strip_mention(text: str, bot_username: str | None) -> str:
    """Remove the bot's @mention from a group question before answering and
    logging it — otherwise the mention token dilutes the retrieval score."""
    if not bot_username:
        return (text or "").strip()
    return re.sub(r"\s+", " ", _mention_pattern(bot_username).sub(" ", text or "")).strip()


class RateLimiter:
    """One question per user per cooldown, so one user can't burn the
    OpenAI key by spamming."""

    def __init__(self, cooldown_seconds: float = 5.0):
        """Create a limiter with the minimum number of seconds between one user's questions."""
        self.cooldown = cooldown_seconds
        self._last_seen: dict[int, float] = {}

    def is_limited(self, user_id: int) -> bool:
        """True when the user asked too recently. A question that passes also
        starts a new cooldown.
        """
        now = time.monotonic()
        last = self._last_seen.get(user_id)
        # A user never seen before is never limited, even when the monotonic
        # clock is still small (a freshly booted host).
        if last is not None and now - last < self.cooldown:
            return True
        self._last_seen[user_id] = now
        return False


class DailyCap:
    """At most `limit` questions per user per calendar day (UTC) — cost
    protection on top of the cooldown. `check` counts the question and
    returns True when the user is over the limit. `when` is injectable
    for tests."""

    def __init__(self, limit: int = 50):
        """Create a cap of `limit` questions per user per UTC day."""
        self.limit = limit
        self._counts: dict[int, tuple[str, int]] = {}

    def check(self, user_id: int, when: datetime | None = None) -> bool:
        """Count one question for the user and return True when they are over the
        day's limit. The count restarts on the first question of a new UTC day.
        """
        today = (when or datetime.now(timezone.utc)).date().isoformat()
        date, count = self._counts.get(user_id, (today, 0))
        if date != today:
            date, count = today, 0
        count += 1
        self._counts[user_id] = (date, count)
        return count > self.limit


def format_stats(stats: dict) -> str:
    """Render the stats dict as the plain-text /stats message (questions cut to fit Telegram's limit)."""
    failed = f", {stats['failed']} failed" if stats.get("failed") else ""
    lines = [
        f"Questions: {stats['total']} total, {stats['answered']} answered, "
        f"{stats['unanswered']} unanswered{failed}."
    ]
    if stats.get("up") or stats.get("down"):
        lines.append(f"Feedback: {stats.get('up', 0)} 👍, {stats.get('down', 0)} 👎.")
    if stats["top_unanswered"]:
        lines.append("")
        lines.append("Most common unanswered:")
        for item in stats["top_unanswered"]:
            # User questions can be up to 4096 chars; truncate so the stats
            # message itself never exceeds Telegram's limit.
            question = item["question"]
            if len(question) > 120:
                question = question[:117] + "…"
            lines.append(f"({item['count']}x) {question}")
    else:
        lines.append("No unanswered questions yet.")
    return "\n".join(lines)
