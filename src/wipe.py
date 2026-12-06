"""Owner-only "Delete data": what each category removes, and the file work.

Stdlib only, so it is testable without the Telegram dependencies. The bot
(main.py) asks the owner to confirm, then calls these functions in a thread
and reports each category's own outcome: a category that could not be fully
removed says so instead of claiming success.

Categories:

  docs      uploaded documents: the documents on disk go back to the ones the
            bot was deployed with (copied at start-up), and the stored copies
            and the stored document list are removed
  logs      the question, unanswered and feedback logs (monthly files), on disk
            and in durable storage
  settings  settings an admin changed from Telegram (the group mode)
  access    the saved passphrase, granted people and invite codes
  all       every category above
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable

from .analytics import log_name_matches
from .docstore import list_documents
from .persist import _write_atomic

log = logging.getLogger("wipe")

CATEGORIES = {
    "docs": "uploaded documents",
    "logs": "question logs",
    "settings": "saved settings",
    "access": "access list",
    "all": "all data",
}
CONFIRM_TEXT = {
    "docs": "Delete uploaded documents?\n\nThe documents go back to the ones the bot was deployed with. Your uploads and their stored copies are removed.",
    "logs": "Delete the question logs?\n\nQuestions, unanswered questions and feedback votes are removed from the disk and from durable storage. Stats start from zero.",
    "settings": "Delete saved settings?\n\nThe group mode goes back to GROUP_MODE from the environment (or the default).",
    "access": "Delete the access list?\n\nThe saved passphrase, every granted person and every invite code are removed. Owners (ADMIN_IDS) keep access.",
    "all": "Delete ALL data?\n\nUploaded documents (back to the deployed ones), question logs, saved settings and the access list.",
}
CONFIRM_SECONDS = 60
# Copies of the deployed documents are kept in memory so they can be put back.
MAX_SNAPSHOT_BYTES = 25 * 1024 * 1024


class WipeError(Exception):
    """A category could not be deleted. The message is safe to show the owner."""


def is_category(value: object) -> bool:
    """True for a known category name."""
    return isinstance(value, str) and value in CATEGORIES


def snapshot_documents(docs_dir: str, exclude_dirs: tuple[str, ...] = (), max_bytes: int = MAX_SNAPSHOT_BYTES) -> dict[str, bytes] | None:
    """The documents on disk as {relative path: bytes}, taken at start-up before
    stored documents are restored. None when they are too large to keep in memory."""
    docs = list_documents(docs_dir, exclude_dirs)
    if sum(size for _, size in docs) > max_bytes:
        log.warning("The deployed documents are over %d MB, so 'Delete data > documents' cannot restore them.", max_bytes // (1024 * 1024))
        return None
    found: dict[str, bytes] = {}
    for rel, _ in docs:
        try:
            with open(os.path.join(docs_dir, rel), "rb") as f:
                found[rel] = f.read()
        except OSError as exc:
            log.warning("Could not copy %s for 'Delete data': %s", rel, exc)
    return found


def reset_documents(docs_dir: str, defaults: dict[str, bytes] | None, exclude_dirs: tuple[str, ...] = ()) -> Callable[[], None]:
    """Make the documents on disk exactly `defaults`. Returns an undo function
    that puts the previous documents back (used when the index cannot be rebuilt).
    Raises WipeError without touching anything when there are no defaults; any
    other failure undoes itself before it is raised."""
    if defaults is None:
        raise WipeError("the deployed documents are too large to keep a copy of, so they cannot be restored")
    if not defaults:
        raise WipeError("no documents came with the deployment, so there is nothing to go back to (the bot needs at least one)")
    current: dict[str, bytes] = {}
    for rel, _ in list_documents(docs_dir, exclude_dirs):
        with open(os.path.join(docs_dir, rel), "rb") as f:
            current[rel] = f.read()

    def undo() -> None:
        """Put the documents back as they were before the reset."""
        for rel in defaults:
            if rel not in current:
                path = os.path.join(docs_dir, rel)
                if os.path.isfile(path):
                    os.unlink(path)
        for rel, data in current.items():
            _write_atomic(os.path.join(docs_dir, rel), data)

    try:
        for rel in current:
            if rel not in defaults:
                os.unlink(os.path.join(docs_dir, rel))
        for rel, data in defaults.items():
            _write_atomic(os.path.join(docs_dir, rel), data)
    except Exception:
        try:
            undo()
        except Exception:
            log.exception("could not undo a partial document reset")
        raise
    return undo


def delete_log_files(bases: list[str]) -> int:
    """Delete the monthly log files of each configured log path from disk. Returns how many."""
    removed = 0
    for base in bases:
        if not base:
            continue
        directory = os.path.dirname(base) or "."
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if log_name_matches(base, name):
                os.unlink(os.path.join(directory, name))
                removed += 1
    return removed
