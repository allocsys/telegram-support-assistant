"""Admin-managed document files: validate, save, list and delete.

Stdlib only, so it is testable without the Telegram dependencies.

Uploads go to the top level of DOCS_DIR under a sanitized name. Every
upload is checked by actually loading it with the normal loader, so a
corrupt file or a scanned (image-only) PDF is refused instead of silently
adding nothing. Saving is atomic (temp file in DOCS_DIR, then rename), and
the temp name starts with '.', which the loader and the index fingerprint
both ignore.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import unicodedata

from .corpus import SUPPORTED_EXTENSIONS, load_documents

# Telegram bots can download files up to 20 MB.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_NAME_CHARS = 100


class DocStoreError(Exception):
    """A refusal with a message that is safe to show the admin."""


class NoTextError(DocStoreError):
    """The file loaded fine but holds no readable text (e.g. a scanned PDF)."""


def safe_filename(name: str | None) -> str:
    """Return a safe top-level file name, or raise DocStoreError.

    Keeps letters/digits (any script), space, '.', '_', '-'; everything else
    becomes '_'. Directories are stripped, leading dots removed, and only the
    supported extensions are accepted.
    """
    raw = unicodedata.normalize("NFC", (name or "").replace("\\", "/").split("/")[-1]).strip()
    cleaned = "".join(c if (c.isalnum() or c in " ._-") else "_" for c in raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        raise DocStoreError("The file has no usable name.")
    ext = os.path.splitext(cleaned)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocStoreError(
            f"Unsupported file type. Send one of: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if cleaned.lower().endswith(".example.md"):
        raise DocStoreError("Names ending in .example.md are ignored by the bot; rename the file.")
    stem, ext_original = os.path.splitext(cleaned)
    if len(cleaned) > MAX_NAME_CHARS:
        stem = stem[: MAX_NAME_CHARS - len(ext_original)].rstrip(" .")
        cleaned = stem + ext_original
    return cleaned


def count_chunks(path: str, name: str) -> int:
    """How many sections the loader reads from `path` (0 = nothing readable).

    The file is copied under its real name into an empty temp dir so the
    loader's extension rules apply exactly as they will in DOCS_DIR.
    """
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(path, os.path.join(tmp, name))
        return len(load_documents(tmp))


def validate_upload(path: str, name: str) -> int:
    """Check a downloaded file; return its section count or raise."""
    size = os.path.getsize(path)
    if size == 0:
        raise DocStoreError("The file is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise DocStoreError(f"The file is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    sections = count_chunks(path, name)
    if sections == 0:
        raise NoTextError(
            "I could not read any text from that file. It may be corrupt, empty, "
            "or a scanned/image-only PDF (those need OCR)."
        )
    return sections


def save_upload(src_path: str, docs_dir: str, name: str) -> tuple[str, bytes | None]:
    """Move `src_path` into docs_dir as `name`, atomically.

    Returns (final_path, previous_bytes). previous_bytes is the replaced
    file's content (None for a new file) so the caller can roll back.
    """
    os.makedirs(docs_dir, exist_ok=True)
    final = os.path.join(docs_dir, name)
    previous: bytes | None = None
    if os.path.isfile(final):
        with open(final, "rb") as f:
            previous = f.read()
    fd, tmp = tempfile.mkstemp(prefix=".upload-", dir=docs_dir)
    os.close(fd)
    try:
        shutil.copyfile(src_path, tmp)
        os.replace(tmp, final)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return final, previous


def rollback_upload(final_path: str, previous: bytes | None) -> None:
    """Undo save_upload: restore the old content, or remove the new file."""
    if previous is None:
        if os.path.exists(final_path):
            os.unlink(final_path)
        return
    with open(final_path, "wb") as f:
        f.write(previous)


def list_documents(docs_dir: str, exclude_dirs: tuple[str, ...] = ()) -> list[tuple[str, int]]:
    """[(relative path, size in bytes)] of the files the bot reads, sorted."""
    excluded = {os.path.abspath(d) for d in exclude_dirs}
    found: list[tuple[str, int]] = []
    for root, dirs, files in os.walk(docs_dir):
        dirs.sort()
        root_abs = os.path.abspath(root)
        if any(root_abs == e or root_abs.startswith(e + os.sep) for e in excluded):
            dirs[:] = []
            continue
        for name in sorted(files):
            if name.startswith((".", "~$")) or name.endswith(".example.md"):
                continue
            if not name.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            path = os.path.join(root, name)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            found.append((os.path.relpath(path, docs_dir), size))
    return found


def resolve_document(docs_dir: str, wanted: str, exclude_dirs: tuple[str, ...] = ()) -> str:
    """Map an admin-typed name to a listed document's relative path.

    Only files from list_documents() can match (exact name, else a unique
    case-insensitive match), so no path outside DOCS_DIR is reachable.
    """
    wanted = (wanted or "").strip()
    if not wanted:
        raise DocStoreError("Give the file name, e.g. /deldoc guide.pdf (see /docs).")
    names = [rel for rel, _ in list_documents(docs_dir, exclude_dirs)]
    if wanted in names:
        return wanted
    matches = [n for n in names if n.lower() == wanted.lower()]
    if len(matches) == 1:
        return matches[0]
    raise DocStoreError(f"No document named {wanted!r}. Send /docs to see the list.")


def delete_document(
    docs_dir: str, wanted: str, exclude_dirs: tuple[str, ...] = ()
) -> tuple[str, bytes]:
    """Delete a listed document; return (its relative path, its bytes) so the
    caller can roll back.

    Refuses to delete the last remaining document: the bot needs at least
    one to answer from.
    """
    rel = resolve_document(docs_dir, wanted, exclude_dirs)
    if len(list_documents(docs_dir, exclude_dirs)) <= 1:
        raise DocStoreError("That is the only document, so I won't delete it. Upload its replacement first.")
    path = os.path.join(docs_dir, rel)
    with open(path, "rb") as f:
        data = f.read()
    os.unlink(path)
    return rel, data


def restore_document(docs_dir: str, rel: str, data: bytes) -> None:
    """Put a deleted document back (rollback for a failed reload)."""
    path = os.path.join(docs_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def format_size(n: int) -> str:
    """Bytes as 'B', 'KB' or 'MB' for the /docs list."""
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / (1024 * 1024):.1f} MB"
