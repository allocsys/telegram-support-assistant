"""Inline-keyboard layouts and callback-data parsing.

Stdlib only: layouts are lists of rows of (label, callback_data) pairs, and
main.py turns them into Telegram markup. callback_data is capped at 64 bytes
by Telegram, so payloads are short codes, never question text.

Screens: a main menu, a paged list of questions (PAGE_SIZE per page, with
Prev/Next), a help screen and, for admins, an admin submenu. Every screen has
a Back or Home button, and a tapped question's answer carries its own Back
button to the page the question was on (the page is worked out from the
question's index, so no state is kept).
"""
from __future__ import annotations

import re

MAX_LABEL = 40
PAGE_SIZE = 6  # questions per page of the list
MAX_QUESTIONS = 60  # most questions the list offers (q:N stays within 3 digits)
Row = list[tuple[str, str]]


def label(text: str) -> str:
    """A button label: whitespace collapsed and cut to MAX_LABEL characters."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t if len(t) <= MAX_LABEL else t[: MAX_LABEL - 1] + "…"


def main_menu(*, admin: bool = False, owner: bool = False, has_questions: bool = True) -> list[Row]:
    """Menu under /start and /help. The admin button is for admins only and the
    Access button for owners only."""
    rows: list[Row] = []
    if has_questions:
        rows.append([("📋 Popular questions", "menu:questions")])
    rows.append([("💡 How to ask", "menu:help")])
    if admin:
        rows.append([("🛠 Admin", "menu:admin")])
    if owner:
        rows.append([("🔑 Access", "acc:home")])
    return rows


def page_count(total: int) -> int:
    """Pages needed for `total` questions (at least 1)."""
    return max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)


def clamp_page(page: int, total: int) -> int:
    """Keep a page number inside 0..last page (a stale button can point past the end)."""
    return min(max(int(page), 0), page_count(total) - 1)


def page_of(index: int) -> int:
    """The list page a question index sits on."""
    return max(int(index), 0) // PAGE_SIZE


def question_page(questions: list[str], page: int = 0) -> list[Row]:
    """One page of question buttons. The index in q:N is the position in the
    whole list; the callback handler re-checks it, since /reload can change
    the list. A Prev / page / Next row appears when there is more than one page."""
    total = len(questions)
    page = clamp_page(page, total)
    start = page * PAGE_SIZE
    rows: list[Row] = [[(label(q), f"q:{start + i}")] for i, q in enumerate(questions[start : start + PAGE_SIZE])]
    pages = page_count(total)
    if pages > 1:
        nav: Row = []
        if page > 0:
            nav.append(("⬅️ Prev", f"menu:qp:{page - 1}"))
        nav.append((f"{page + 1}/{pages}", "menu:noop"))
        if page < pages - 1:
            nav.append(("Next ➡️", f"menu:qp:{page + 1}"))
        rows.append(nav)
    rows.append([("🏠 Home", "menu:home")])
    return rows


def back_rows(target: str = "menu:home", text: str = "⬅️ Back") -> list[Row]:
    """A single Back button."""
    return [[(text, target)]]


def feedback_buttons() -> list[Row]:
    """The 👍/👎 row shown under real answers."""
    return [[("👍 Helpful", "fb:up"), ("👎 Not helpful", "fb:down")]]


def answer_buttons(page: int = 0, *, feedback: bool = True) -> list[Row]:
    """Keyboard under an answer shown in the menu message: the vote row (real
    answers only) and Back-to-the-list-page / Home."""
    rows: list[Row] = feedback_buttons() if feedback else []
    rows.append([("⬅️ Back to questions", f"menu:qp:{max(int(page), 0)}"), ("🏠 Home", "menu:home")])
    return rows


def admin_menu(*, owner: bool = False) -> list[Row]:
    """The admin submenu. Delete data is for owners only."""
    rows: list[Row] = [
        [("🔄 Reload documents", "admin:reload"), ("📊 Stats", "admin:stats")],
        [("📄 Documents", "admin:docs"), ("⬆️ Upload", "admin:upload")],
        [("👥 Group mode", "admin:groupmode"), ("📋 Chat log", "admin:log")],
    ]
    if owner:
        rows.append([("🗑 Delete data", "del:home")])
    rows.append([("⬅️ Back", "menu:home")])
    return rows


DELETE_BUTTONS = {
    "docs": "📄 Uploaded documents",
    "logs": "📝 Question logs",
    "settings": "⚙️ Saved settings",
    "access": "🔑 Access list",
    "all": "⚠️ Everything",
}


def delete_menu() -> list[Row]:
    """The Delete data screen: one button per category, then Back."""
    rows: list[Row] = [[(text, f"del:cat:{cat}")] for cat, text in DELETE_BUTTONS.items()]
    rows.append([("⬅️ Back", "menu:admin")])
    return rows


def delete_confirm(cat: str) -> list[Row]:
    """Confirm or cancel deleting one category."""
    return [[("✅ Yes, delete", f"del:ok:{cat}")], [("❌ Cancel", "del:home")]]


GROUP_MODE_LABELS = {
    "mention": "@mentions only",
    "questions": 'Questions (with "?")',
    "all": "Every message",
}


def group_mode_buttons(current: str) -> list[Row]:
    """Group mode picker: the current mode is ticked; reset goes back to GROUP_MODE."""
    rows: list[Row] = [
        [(("✅ " if mode == current else "") + label, f"admin:gm:{mode}")] for mode, label in GROUP_MODE_LABELS.items()
    ]
    rows.append([("↩️ Reset to default", "admin:gm:reset")])
    rows.append([("⬅️ Back", "menu:admin")])
    return rows


_CALLBACK = re.compile(
    r"^(?:q:(?P<q>\d{1,3})"
    r"|fb:(?P<fb>up|down)"
    r"|menu:qp:(?P<page>\d{1,3})"
    r"|menu:(?P<menu>questions|help|home|admin|noop)"
    r"|admin:gm:(?P<gm>mention|questions|all|reset)"
    r"|admin:(?P<admin>reload|stats|docs|upload|groupmode|log)"
    r"|del:(?P<del>home)"
    r"|del:cat:(?P<delcat>docs|logs|settings|access|all)"
    r"|del:ok:(?P<delok>docs|logs|settings|access|all)"
    r"|acc:(?P<acc>home|invites|people|pass)"
    r"|acc:new:(?P<accnew>user|admin)"
    r"|acc:rinv:(?P<rinv>[0-9a-f]{8})"
    r"|acc:rusr:(?P<rusr>\d{1,20}))$"
)


def parse_callback(data: object) -> dict | None:
    """'q:3' -> {'type': 'question', 'index': 3}; unknown or garbled -> None."""
    if not isinstance(data, str) or len(data) > 64:
        return None
    m = _CALLBACK.match(data)
    if not m:
        return None
    if m.group("q") is not None:
        return {"type": "question", "index": int(m.group("q"))}
    if m.group("fb"):
        return {"type": "feedback", "vote": m.group("fb")}
    if m.group("page") is not None:
        return {"type": "menu", "action": "page", "page": int(m.group("page"))}
    if m.group("menu"):
        return {"type": "menu", "action": m.group("menu")}
    if m.group("gm"):
        return {"type": "admin", "action": "gm", "mode": m.group("gm")}
    if m.group("del"):
        return {"type": "delete", "action": "home"}
    if m.group("delcat"):
        return {"type": "delete", "action": "cat", "cat": m.group("delcat")}
    if m.group("delok"):
        return {"type": "delete", "action": "ok", "cat": m.group("delok")}
    if m.group("acc"):
        return {"type": "access", "action": m.group("acc")}
    if m.group("accnew"):
        return {"type": "access", "action": "new", "role": m.group("accnew")}
    if m.group("rinv"):
        return {"type": "access", "action": "rinv", "id": m.group("rinv")}
    if m.group("rusr"):
        return {"type": "access", "action": "rusr", "id": m.group("rusr")}
    return {"type": "admin", "action": m.group("admin")}
