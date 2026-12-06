"""Admin log view: recent questions, recent live-agent chats and a CSV export.

Reads the monthly question and escalation logs written by analytics.py and
handoff.py. Nothing here writes to a log. Users are shown only as the short
hash the escalation log already stores, never as a Telegram id.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime

from src.analytics import _monthly_path, read_jsonl

TELEGRAM_LIMIT = 4000  # a little under Telegram's 4096-char message limit
STATUS_ICON = {"answered": "✅", "unanswered": "❓", "failed": "⚠️"}


def recent_questions(questions_log: str, limit: int = 10) -> list[dict]:
    """The latest questions of this month, newest first."""
    if not questions_log:
        return []
    records = read_jsonl(_monthly_path(questions_log))
    return list(reversed(records[-limit:])) if limit > 0 else []


def recent_chats(escalation_log: str, limit: int = 5) -> list[dict]:
    """The latest live-agent chats of this month, newest first.

    A chat is shown once, from its "closed" record (which holds the whole
    transcript). A chat that was opened but never closed shows from its "opened" record.
    """
    if not escalation_log or limit <= 0:
        return []
    records = read_jsonl(_monthly_path(escalation_log))
    closed_keys = {(r.get("user"), r.get("reason")) for r in records if r.get("event") == "closed"}
    chats: list[dict] = []
    for r in records:
        if r.get("event") == "closed":
            chats.append(r)
        elif r.get("event") == "opened" and (r.get("user"), r.get("reason")) not in closed_keys:
            chats.append(r)
    chats.sort(key=lambda r: str(r.get("ts", "")))
    return list(reversed(chats[-limit:]))


def _clip(text: object, size: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= size else text[: size - 1] + "…"


def _when(ts: object) -> str:
    try:
        return datetime.fromisoformat(str(ts)).strftime("%d %b %H:%M")
    except ValueError:
        return "?"


def _first_customer_line(chat: dict) -> str:
    for turn in chat.get("transcript") or []:
        if isinstance(turn, dict) and turn.get("role") == "user":
            return _clip(turn.get("text"), 80)
    return ""


def format_log(questions: list[dict], chats: list[dict] | None = None) -> str:
    """The plain-text /log message (cut to fit Telegram's limit)."""
    lines = ["Recent questions (UTC):"]
    if not questions:
        lines.append("None yet this month.")
    for q in questions:
        icon = STATUS_ICON.get(str(q.get("status")), "•")
        lines.append(f"{icon} {_when(q.get('ts'))} {_clip(q.get('question'), 100)}")
    if chats is not None:
        lines.append("")
        lines.append("Recent live-agent chats:")
        if not chats:
            lines.append("None yet this month.")
        for c in chats:
            state = "closed" if c.get("event") == "closed" else "open or unfinished"
            first = _first_customer_line(c)
            lines.append(
                f"💬 {_when(c.get('ts'))} {c.get('reason', '?')}, {c.get('turns', 0)} turns, "
                f"{state}, user {c.get('user') or '?'}" + (f": {first}" if first else "")
            )
    lines.append("")
    lines.append("/log export sends this month as a CSV file.")
    text = "\n".join(lines)
    return text if len(text) <= TELEGRAM_LIMIT else text[: TELEGRAM_LIMIT - 1] + "…"


def export_csv(questions_log: str, escalation_log: str = "") -> bytes:
    """This month's questions and live-agent chats as one UTF-8 CSV.

    Columns: type, time, status, detail. For a chat "detail" is the transcript,
    one "role: text" per line. Cells starting with = + - @ get a leading
    apostrophe so a spreadsheet does not run them as formulas.
    """
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["type", "time", "status", "detail"])
    for q in read_jsonl(_monthly_path(questions_log)) if questions_log else []:
        writer.writerow(["question", q.get("ts", ""), q.get("status", ""), _safe_cell(q.get("question"))])
    for c in read_jsonl(_monthly_path(escalation_log)) if escalation_log else []:
        turns = [t for t in (c.get("transcript") or []) if isinstance(t, dict)]
        detail = "\n".join(f"{t.get('role', '?')}: {t.get('text', '')}" for t in turns)
        status = f"{c.get('event', '')} ({c.get('reason', '?')}, user {c.get('user') or '?'})"
        writer.writerow(["chat", c.get("ts", ""), status, _safe_cell(detail)])
    return ("﻿" + out.getvalue()).encode("utf-8")


def _safe_cell(value: object) -> str:
    text = str(value or "")
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text
