"""Question logging and stats (JSONL files, one record per line).

A corrupt line never breaks /stats: it is skipped. A question that was
answered but failed to send is logged as "failed", not "answered".
Logs rotate monthly (questions-2026-11.log, ...) so a busy bot's log never
grows forever and /stats only reads the current month. All counts come
from questions.log alone, so the two files can never disagree.
"""
from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter
from datetime import datetime, timezone

# Appends run on asyncio.to_thread threads; without a lock two threads can
# interleave partial lines in the same file.
_WRITE_LOCK = threading.Lock()

# Called with the file path after every appended line (the persistence layer
# uses it to save the log soon). Never allowed to break logging.
_APPEND_HOOK = None


def set_append_hook(hook) -> None:
    """Register a function called with the file path after every log line is
    appended (the persistence layer uses it to save the log soon).
    """
    global _APPEND_HOOK
    _APPEND_HOOK = hook


def current_log_files(*paths: str | None) -> list[str]:
    """The monthly file for each configured log path, for the current month."""
    return [_monthly_path(p) for p in paths if p]


def log_name_matches(base: str, name: str) -> bool:
    """True when `name` (a file name) is a monthly log of the configured path `base`:
    questions.log -> questions-2026-11.log (any month)."""
    stem, ext = os.path.splitext(os.path.basename(base))
    return re.fullmatch(re.escape(stem) + r"-\d{4}-\d{2}" + re.escape(ext), name) is not None


def _monthly_path(path: str, when: datetime | None = None) -> str:
    """questions.log -> questions-2026-11.log (same directory)."""
    when = when or datetime.now(timezone.utc)
    base, ext = os.path.splitext(path)
    return f"{base}-{when:%Y-%m}{ext}"


def _append_jsonl(path: str, record: dict) -> None:
    """Append one JSON record to a log file.

    A lock keeps concurrent answers from interleaving lines. New files are
    created owner-only (0600) because the logs hold users' raw questions. The
    append hook runs afterwards and can never break logging.
    """
    with _WRITE_LOCK:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Logs hold users' raw questions, so new files are owner-only (0600).
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    hook = _APPEND_HOOK
    if hook is not None:
        try:
            hook(path)
        except Exception:
            pass


def log_question(
    *,
    questions_log: str,
    unanswered_log: str,
    question: str,
    mode: str,
    delivered: bool,
    best_source: str | None,
) -> None:
    """Record one question in the monthly log.

    Status is "unanswered" when the bot fell back to the unknown reply,
    "failed" when nothing reached the user, otherwise "answered". Unanswered
    questions are also written to their own log, which is the list an owner
    reads to see which gaps to fill in the documents.
    """
    status = "unanswered" if mode == "fallback" else ("failed" if not delivered else "answered")
    _append_jsonl(
        _monthly_path(questions_log),
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "status": status,
            "mode": mode,
            "source": best_source,
        },
    )
    if mode == "fallback":
        _append_jsonl(_monthly_path(unanswered_log), {"ts": datetime.now(timezone.utc).isoformat(), "question": question})


def log_feedback(*, feedback_log: str, vote: str, preview: str | None) -> None:
    """Record a 👍/👎 vote. Stores a short preview of the answer, no user id."""
    _append_jsonl(
        _monthly_path(feedback_log),
        {"ts": datetime.now(timezone.utc).isoformat(), "vote": vote, "preview": (preview or "")[:80]},
    )


def read_jsonl(path: str) -> list[dict]:
    """Read a JSONL file, skipping corrupt lines instead of dying on them.

    Only JSON objects count — a line that parses as a list or a string is
    skipped too, since get_stats calls .get() on every record.
    """
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
    except FileNotFoundError:
        return []
    out: list[dict] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # Skip a corrupt line; the rest of the log still counts.
        if isinstance(record, dict):
            out.append(record)
    return out


def get_stats(questions_log: str, unanswered_log: str, feedback_log: str | None = None) -> dict:
    """Summarise this month's logs: totals by status, 👍/👎 votes and the five
    most frequent unanswered questions.
    """
    questions = read_jsonl(_monthly_path(questions_log))
    counts = Counter(q.get("status") for q in questions)
    top = Counter(q.get("question") for q in questions if q.get("status") == "unanswered" and q.get("question"))
    votes = Counter(v.get("vote") for v in read_jsonl(_monthly_path(feedback_log))) if feedback_log else Counter()
    return {
        "up": votes.get("up", 0),
        "down": votes.get("down", 0),
        "total": len(questions),
        "answered": counts.get("answered", 0),
        "unanswered": counts.get("unanswered", 0),
        "failed": counts.get("failed", 0),
        "top_unanswered": [{"question": q, "count": n} for q, n in top.most_common(5)],
    }
