"""Load the client's documents and split them into retrievable chunks.

Sources: .md and .txt (plain text), .docx (Word, read with the standard
library, one chunk per heading section), .pdf (pypdf, imported lazily so
the rest of the bot works without it). Files are found recursively under
DOCS_DIR; a file starting with '.' or '~$' (Word lock files), or ending in
'.example.md', is skipped. Old binary .doc files are not readable: they are
skipped with a hint to save as .docx.

A PDF whose reader is unavailable (pypdf not installed) or unreadable is
skipped with a warning instead of taking the whole bot down — the other
documents still answer.

Each chunk carries its source (file + page, when known) so answers can cite
where they came from. fingerprint() hashes the docs directory so the bot
knows when the documents changed and the index must be rebuilt.
"""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass

from .docxdoc import DocxError, read_docx

log = logging.getLogger(__name__)

# Text read from a scanned PDF by OCR (see ocr.py): '<name>.ocr.txt', pages
# separated by a form feed. It is cited as '<name>.pdf, p. N'.
OCR_SUFFIX = ".ocr.txt"
PAGE_BREAK = "\f"


@dataclass
class Chunk:
    """A passage of a document: its text, the file it came from and (for PDFs) the page."""
    text: str
    source: str  # e.g. "guide.pdf" or "faq.md"
    page: int | None = None  # 1-based page for PDFs, None otherwise

    def label(self) -> str:
        """Human-readable origin, e.g. 'guide.pdf, p. 3' or 'faq.md'; shown as the source."""
        return f"{self.source}, p. {self.page}" if self.page else self.source


def load_documents(docs_dir: str) -> list[Chunk]:
    """Load every supported file under docs_dir as one chunk per page/section."""
    docs: list[Chunk] = []
    for root, _dirs, files in os.walk(docs_dir):
        for name in sorted(files):
            if name.startswith((".", "~$")) or name.endswith(".example.md"):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, docs_dir)
            lower = name.lower()
            if lower.endswith(".md"):
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                docs.extend(_split_markdown(text, rel))
            elif lower.endswith(OCR_SUFFIX):
                docs.extend(_load_ocr_text(path, rel))
            elif lower.endswith(".txt"):
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                if text.strip():
                    docs.append(Chunk(text=text, source=rel))
            elif lower.endswith(".docx"):
                try:
                    docs.extend(_load_docx(path, rel))
                except (DocxError, OSError) as exc:  # unreadable: warn, keep the rest
                    log.warning("Skipping unreadable Word file %s: %s", rel, exc)
            elif lower.endswith(".doc"):
                log.warning("Skipping %s: old .doc is not supported, save it as .docx", rel)
            elif lower.endswith(".pdf"):
                try:
                    docs.extend(_load_pdf(path, rel))
                except Exception as exc:  # unreadable PDF: warn, keep the rest
                    log.warning("Skipping unreadable PDF %s: %s", rel, exc)
            # Other extensions are ignored silently.
    return docs


def _split_markdown(text: str, rel: str) -> list[Chunk]:
    """Split a markdown file into one chunk per `## ` section.

    Without this, a whole FAQ file would be a single chunk and an extractive
    answer would return the entire file instead of the matching entry.
    Text before the first heading becomes its own chunk when non-empty.
    """
    chunks: list[Chunk] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            joined = "\n".join(current).strip()
            if joined:
                chunks.append(Chunk(text=joined, source=rel))
            current = [line]
        else:
            current.append(line)
    joined = "\n".join(current).strip()
    if joined:
        chunks.append(Chunk(text=joined, source=rel))
    return chunks


def _load_ocr_text(path: str, rel: str) -> list[Chunk]:
    """One chunk per non-blank page of OCR text, sourced as the original PDF."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    source = rel[: -len(OCR_SUFFIX)] + ".pdf"
    return [
        Chunk(text=page.strip(), source=source, page=number)
        for number, page in enumerate(text.split(PAGE_BREAK), start=1)
        if page.strip()
    ]


def _load_docx(path: str, rel: str) -> list[Chunk]:
    """One chunk per heading section; the heading stays in the chunk text."""
    chunks: list[Chunk] = []
    for heading, body in read_docx(path):
        text = f"## {heading}\n{body}".strip() if heading else body
        if text:
            chunks.append(Chunk(text=text, source=rel))
    return chunks


def _load_pdf(path: str, rel: str) -> list[Chunk]:
    """Read a PDF with pypdf, one Chunk per page that has a text layer.

    Pages without text (scans) produce nothing here; admin upload handles
    scanned PDFs separately with OCR (src/ocr.py).
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to read PDF documents (pip install pypdf)"
        ) from exc
    reader = PdfReader(path)
    chunks: list[Chunk] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(Chunk(text=text, source=rel, page=i))
    return chunks


def split_chunks(docs: list[Chunk], chunk_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split long documents into overlapping windows so retrieval stays precise.

    Short documents pass through untouched; long ones are cut on paragraph
    or sentence boundaries where possible, hard-cut only as a last resort.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    overlap = max(0, min(overlap, chunk_chars - 1))
    out: list[Chunk] = []
    for doc in docs:
        text = doc.text.strip()
        if len(text) <= chunk_chars:
            out.append(Chunk(text=text, source=doc.source, page=doc.page))
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_chars, len(text))
            if end < len(text):
                # Prefer a paragraph or sentence break inside the window.
                cut = max(
                    text.rfind("\n\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind("\n", start, end),
                )
                if cut > start + chunk_chars // 2:
                    end = cut + 1
            out.append(Chunk(text=text[start:end].strip(), source=doc.source, page=doc.page))
            if end >= len(text):
                break
            # Always move forward, even with a large overlap: a sentence
            # break can make `end` land near the middle of the window, and
            # `end - overlap` would then stall or go backwards forever.
            start = max(start + 1, end - overlap)
    return [c for c in out if c.text]


SUPPORTED_EXTENSIONS = (".md", ".txt", ".docx", ".pdf")


def fingerprint(docs_dir: str, exclude_dirs: tuple[str, ...] = ()) -> str:
    """Stable hash of the documents only: names, sizes, mtimes.

    Only supported document extensions count, and only the files
    load_documents() would actually read: logs, the vector index directory,
    and `.example.md` files are excluded, so answering a question (which
    appends to the logs) never invalidates the index. Traversal is sorted
    so the hash is stable across runs.
    """
    excluded = {os.path.abspath(d) for d in exclude_dirs}
    h = hashlib.sha256()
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
                st = os.stat(path)
            except OSError:
                continue
            h.update(os.path.relpath(path, docs_dir).encode())
            h.update(str(st.st_size).encode())
            h.update(str(int(st.st_mtime)).encode())
    return h.hexdigest()
