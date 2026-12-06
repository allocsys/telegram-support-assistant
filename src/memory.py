"""Short-term conversation memory: the last exchange per (chat, user), so a
follow-up question ("and what about refunds?") can be answered in
context instead of starting from zero. In-memory only, one exchange
per key, 10-minute TTL, bounded to 500 keys (least recently used
evicted first). It is context only: the previous answer is never sent
as the answer, and the grounding checks in answer.py still apply to
every reply.
"""
from __future__ import annotations

import re
import time

TTL_SECONDS = 600
MAX_USERS = 500

# "so", "then", "what if" and "this" are deliberately NOT here: they start
# ordinary standalone questions ("So what are your hours?", "Is this
# service available in my country?") and would misfire. "that" stays:
# "how much is that?" is a genuine follow-up, and "that" as a determiner
# ("that service") is the rarer misfire. The Persian/Arabic "و" (and) is
# the one non-English starter: "و قیمتش؟" ("and its price?") is a
# follow-up, while "وضعیت…" ("status…") is not, because the conjunction
# is followed by a space.
_CONTINUATION = re.compile(
    r"^(and|but|what about|how about|and what|and how)\b",
    re.IGNORECASE,
)
_CONTINUATION_FA = re.compile(r"^و(\s|$)")
_PRONOUN = re.compile(
    r"\b(it|that|those|them|they|he|she|its|their)\b", re.IGNORECASE
)


def conversation_key(chat_id, user_id, thread_id=None):
    """Memory key for one conversation.

    (chat, user) normally; (chat, topic, user) inside a topic, so a pronoun
    question in one topic never picks up another topic's context. Falls
    back to the user id alone when the chat id is unknown (tests).
    """
    if chat_id is None or user_id is None:
        return user_id
    if thread_id:
        return (chat_id, thread_id, user_id)
    return (chat_id, user_id)


def is_follow_up(question: str, previous: dict | None) -> bool:
    """True when the question only makes sense with the previous exchange:
    it starts with a continuation word ("and the price?") or refers back
    with a pronoun ("is it free?"). A standalone question is never a
    follow-up, even when the user asked something before."""
    if not previous:
        return False
    q = (question or "").strip().lower()
    if not q:
        return False
    return bool(
        _CONTINUATION.search(q) or _CONTINUATION_FA.search(q) or _PRONOUN.search(q)
    )


class ConversationMemory:
    """Last exchange per key (a user id, or a (chat id, user id) tuple):
    {"question": ..., "answer": ..., "at": ...}."""

    def __init__(self, ttl_seconds: int = TTL_SECONDS, max_users: int = MAX_USERS, now=None):
        """Create the store: entries expire after `ttl_seconds`; at most `max_users` are kept."""
        self.ttl = ttl_seconds
        self.max_users = max_users
        self._now = now or time.time
        self._turns: dict = {}

    def remember(self, user_id, question: str, answer: str) -> None:
        """Save the user's latest question and the answer given; the oldest entry is dropped when the store is full."""
        if user_id is None:
            return
        if len(self._turns) >= self.max_users and user_id not in self._turns:
            del self._turns[next(iter(self._turns))]  # oldest first
        self._turns[user_id] = {"question": question, "answer": answer, "at": self._now()}

    def recall(self, user_id) -> dict | None:
        """The user's last exchange, or None if there is none or it expired.
        Recalling refreshes the entry's position so active users are not evicted.
        """
        turn = self._turns.get(user_id)
        if turn is None:
            return None
        if self._now() - turn["at"] > self.ttl:
            del self._turns[user_id]
            return None
        # Recalling counts as use: refresh the position so an active user
        # is not evicted while a stale entry survives (plain dicts keep
        # insertion order but have no move_to_end).
        self._turns[user_id] = self._turns.pop(user_id)
        return {"question": turn["question"], "answer": turn["answer"]}

    def clear(self) -> None:
        """Forget everyone (after /reload)."""
        self._turns.clear()

    def __len__(self) -> int:
        """Number of remembered conversations."""
        return len(self._turns)
