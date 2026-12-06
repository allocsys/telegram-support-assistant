"""Live-agent handoff: sessions, short in-memory transcripts and the escalation log.

Stdlib only. A customer who asks for a human (or gets no answer from the
documents) is "handed off": the bot opens a topic in the staff chat, posts the
recent conversation there, and relays messages both ways until an agent sends
/done or the customer sends /endchat.

Privacy: transcripts live in memory only, are capped per chat (MAX_TURNS turns
of MAX_TURN_CHARS characters), and are dropped after IDLE_SECONDS without
activity. The escalation log keeps the transcript of a handed-off chat, with
the user id replaced by a short hash.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.analytics import _append_jsonl, _monthly_path, read_jsonl

MAX_TURNS = 30
MAX_TURN_CHARS = 600
MAX_CHATS = 2000  # chats whose transcript is kept at once; the least recent is dropped
IDLE_SECONDS = 24 * 3600
HEADER_CHARS = 3000

ROLE_LABEL = {"user": "Customer", "bot": "Bot", "agent": "Agent"}


@dataclass
class Session:
    """One handed-off chat."""

    chat_id: int
    user_id: int | None
    name: str
    started: float
    reason: str = "requested"
    thread_id: int | None = None  # forum topic in the staff chat, if it has topics
    header_id: int | None = None  # first message posted in the staff chat
    staff_ids: set[int] = field(default_factory=set)  # staff-chat messages that belong to this chat
    last_active: float = 0.0


class HandoffStore:
    """Transcripts and open handoff sessions. All methods are synchronous and
    never await, so they are atomic inside the asyncio event loop."""

    def __init__(self, max_turns: int = MAX_TURNS, idle_seconds: int = IDLE_SECONDS, clock=time.time):
        self.max_turns = max_turns
        self.idle_seconds = idle_seconds
        self._clock = clock
        self._turns: OrderedDict[int, list[tuple[str, str]]] = OrderedDict()
        self._touched: dict[int, float] = {}
        self._sessions: dict[int, Session] = {}

    # transcripts -------------------------------------------------------
    def record(self, chat_id: int, role: str, text: str) -> None:
        """Append one turn (role: user, bot or agent). Empty text is ignored."""
        text = " ".join(str(text or "").split())
        if not text:
            return
        self._prune()
        turns = self._turns.setdefault(chat_id, [])
        turns.append((role, text[:MAX_TURN_CHARS]))
        del turns[: -self.max_turns]
        self._turns.move_to_end(chat_id)
        self._touched[chat_id] = self._clock()
        while len(self._turns) > MAX_CHATS:
            old, _ = self._turns.popitem(last=False)
            self._touched.pop(old, None)
        session = self._sessions.get(chat_id)
        if session is not None:
            session.last_active = self._clock()

    def transcript(self, chat_id: int) -> list[tuple[str, str]]:
        """The recent turns of a chat, oldest first."""
        return list(self._turns.get(chat_id, ()))

    def forget(self, chat_id: int) -> None:
        self._turns.pop(chat_id, None)
        self._touched.pop(chat_id, None)

    # sessions ----------------------------------------------------------
    def open(self, chat_id: int, user_id: int | None, name: str, reason: str = "requested") -> tuple[Session, bool]:
        """Open a session. Returns (session, created); created is False when one was already open."""
        self._prune()
        existing = self._sessions.get(chat_id)
        if existing is not None:
            return existing, False
        now = self._clock()
        session = Session(chat_id=chat_id, user_id=user_id, name=name, started=now, reason=reason, last_active=now)
        self._sessions[chat_id] = session
        return session, True

    def get(self, chat_id: int) -> Session | None:
        self._prune()
        return self._sessions.get(chat_id)

    def attach(self, chat_id: int, thread_id: int | None, header_id: int | None) -> None:
        """Remember where in the staff chat this session lives."""
        session = self._sessions.get(chat_id)
        if session is None:
            return
        session.thread_id = thread_id
        session.header_id = header_id
        if header_id is not None:
            session.staff_ids.add(header_id)

    def track(self, chat_id: int, staff_message_id: int) -> None:
        """A message the bot posted in the staff chat for this session; an agent
        reply to it is routed back to the customer."""
        session = self._sessions.get(chat_id)
        if session is not None:
            session.staff_ids.add(staff_message_id)

    def find(self, thread_id: int | None = None, reply_to: int | None = None) -> Session | None:
        """The session an agent's message belongs to: by forum topic first, else by the message it replies to."""
        self._prune()
        for session in self._sessions.values():
            if thread_id is not None and session.thread_id == thread_id:
                return session
        if reply_to is not None:
            for session in self._sessions.values():
                if reply_to in session.staff_ids:
                    return session
        return None

    def close(self, chat_id: int) -> Session | None:
        """End a session and drop its transcript. Returns the closed session, or None."""
        session = self._sessions.pop(chat_id, None)
        self.forget(chat_id)
        return session

    def open_count(self) -> int:
        self._prune()
        return len(self._sessions)

    def _prune(self) -> None:
        """Drop transcripts and sessions that have been idle too long."""
        cutoff = self._clock() - self.idle_seconds
        for chat_id in [c for c, t in self._touched.items() if t < cutoff]:
            self.forget(chat_id)
        for chat_id in [c for c, s in self._sessions.items() if s.last_active < cutoff]:
            self._sessions.pop(chat_id, None)


def format_transcript(turns: list[tuple[str, str]], max_chars: int = HEADER_CHARS) -> str:
    """Turns as 'Customer: ...' lines, newest kept when the text has to be cut."""
    lines = [f"{ROLE_LABEL.get(role, role)}: {text}" for role, text in turns]
    out: list[str] = []
    total = 0
    for line in reversed(lines):
        if total + len(line) + 1 > max_chars and out:
            out.append("…")
            break
        out.append(line[:max_chars])
        total += len(line) + 1
    return "\n".join(reversed(out))


def staff_header(session: Session, turns: list[tuple[str, str]]) -> str:
    """The first message in the staff chat for a new handoff."""
    reason = "customer asked for a person" if session.reason == "requested" else "the documents had no answer"
    body = format_transcript(turns) if turns else "(no earlier messages)"
    return (
        f"🙋 New chat: {session.name} ({reason})\n"
        "Reply in this topic (or reply to this message) to answer the customer. /done ends the chat.\n\n"
        f"Recent messages:\n{body}"
    )


def user_hash(user_id: int | None) -> str | None:
    """A short stable hash of a user id, so the log can group a person's chats without storing the id."""
    if user_id is None:
        return None
    return hashlib.sha256(str(user_id).encode()).hexdigest()[:10]


def log_escalation(
    path: str,
    event: str,
    session: Session,
    turns: list[tuple[str, str]],
    closed_by: str | None = None,
) -> None:
    """Append an escalation record. event: opened or closed. Never raises."""
    if not path:
        return
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "reason": session.reason,
        "user": user_hash(session.user_id),
        "turns": len(turns),
        "transcript": [{"role": role, "text": text} for role, text in turns],
    }
    if event == "closed":
        record["closed_by"] = closed_by or "unknown"
        record["seconds"] = int(max(0, time.time() - session.started))
    try:
        _append_jsonl(_monthly_path(path), record)
    except Exception:
        pass


def get_escalation_stats(path: str) -> dict:
    """Counts for /stats from the current month's escalation log."""
    records = read_jsonl(_monthly_path(path)) if path else []
    opened = [r for r in records if r.get("event") == "opened"]
    closed = [r for r in records if r.get("event") == "closed"]
    return {
        "opened": len(opened),
        "closed": len(closed),
        "reasons": dict(Counter(str(r.get("reason", "?")) for r in opened)),
        "closed_by": dict(Counter(str(r.get("closed_by", "?")) for r in closed)),
    }


def format_escalation_stats(stats: dict) -> str:
    """One short block appended to /stats."""
    if not stats["opened"]:
        return "Live-agent chats this month: none."
    reasons = ", ".join(f"{n} {r}" for r, n in sorted(stats["reasons"].items()))
    return f"Live-agent chats this month: {stats['opened']} opened ({reasons}), {stats['closed']} closed."
