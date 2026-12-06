"""OCR for scanned (image-only) PDFs, read by Gemini's vision input.

A scanned PDF has no text layer, so pypdf finds nothing to index. When an
admin uploads one, each page's image is pulled out with pypdf (+ Pillow),
shrunk, and sent to Gemini through the same key/model cascade the answers
use. The transcribed text is saved as `<name>.ocr.txt`, one page per
form-feed-separated block, so the bot answers from it like any other document
and still cites the page ("manual.pdf, p. 3"). OCR runs once, at upload time:
reloads and restarts never repeat it, and the text file is stored like any
other document (durable storage included).

Nothing is saved if any page cannot be read, so a half-scanned document never
silently answers from partial text. Only Gemini is used (images are not sent
to OpenAI), so GEMINI_API_KEYS must be set. A page is one API call: the free
tier's per-minute and per-day limits apply, which is why OCR_MAX_PAGES caps
the size of a document and a failed page is retried after a pause.
"""
from __future__ import annotations

import io
import logging
import os
import time
from typing import Callable

from .corpus import OCR_SUFFIX, PAGE_BREAK
from .docstore import MAX_NAME_CHARS

log = logging.getLogger(__name__)

OCR_PROMPT = (
    "Transcribe all the text on this scanned page exactly as written, in "
    "reading order, keeping paragraph breaks and writing tables as plain "
    "text rows. Do not translate, summarise or add commentary. If the page "
    "has no readable text, reply with exactly: [NO TEXT]"
)
NO_TEXT_MARKER = "[NO TEXT]"

MAX_IMAGE_SIDE = 2000  # longest edge sent to Gemini, in pixels
MIN_IMAGE_SIDE = 300  # smaller images (logos, stamps) are not a scanned page
PAGE_ATTEMPTS = 4
RETRY_WAIT_S = 20.0


class OcrError(Exception):
    """OCR could not finish; the message is safe to show the admin."""


def ocr_name(name: str) -> str:
    """'Manual.pdf' -> 'Manual.ocr.txt' (kept within the file-name limit)."""
    stem = os.path.splitext(name)[0][: MAX_NAME_CHARS - len(OCR_SUFFIX)].rstrip(" .")
    return (stem or "scan") + OCR_SUFFIX


def page_image_jpeg(page) -> bytes | None:
    """The page's biggest image as JPEG bytes (longest edge <= MAX_IMAGE_SIDE),
    or None when the page has no image large enough to be a scan."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise OcrError("OCR needs the Pillow package (pip install pillow).") from exc
    try:
        items = list(page.images)
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types on odd files
        raise OcrError(f"could not read an image from the PDF ({exc})") from exc
    best = None
    best_pixels = 0
    for item in items:
        try:
            img = Image.open(io.BytesIO(item.data))
            width, height = img.size
        except Exception:  # noqa: BLE001 - undecodable or too-large image: ignore it
            continue
        if min(width, height) >= MIN_IMAGE_SIDE and width * height > best_pixels:
            best, best_pixels = img, width * height
    if best is None:
        return None
    best.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    if best.mode not in ("RGB", "L"):
        best = best.convert("RGB")
    buf = io.BytesIO()
    best.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _read_page(chat, jpeg: bytes, number: int, sleep: Callable[[float], None], retry_wait: float) -> str:
    """OCR one page image with Gemini, retrying a few times with a pause (quota
    and overload errors usually pass). Raises OcrError if every attempt fails,
    so a document is never saved half-read. Returns '' for a page with no text.
    """
    last: Exception | None = None
    for attempt in range(PAGE_ATTEMPTS):
        try:
            text = chat(OCR_PROMPT, image=("image/jpeg", jpeg), max_output_tokens=8192, timeout_s=60.0)
            break
        except Exception as exc:  # noqa: BLE001 - quota, overload, network: wait and retry
            last = exc
            log.warning("OCR page %d attempt %d/%d failed: %s", number, attempt + 1, PAGE_ATTEMPTS, exc)
            if attempt < PAGE_ATTEMPTS - 1:
                sleep(retry_wait)
    else:  # for/else: every attempt failed, so nothing is saved for this document
        raise OcrError(
            f"Gemini could not read page {number} ({str(last)[:150]}). Nothing was saved. "
            "Try again in a few minutes: the free tier limits requests per minute and per day."
        )
    text = (text or "").replace(PAGE_BREAK, " ").strip()
    return "" if text.upper() == NO_TEXT_MARKER else text


def ocr_pages(
    pages,
    chat,
    *,
    max_pages: int,
    prepare: Callable = page_image_jpeg,
    sleep: Callable[[float], None] = time.sleep,
    retry_wait: float = RETRY_WAIT_S,
) -> list[str]:
    """Transcribe every page; blank pages stay '' so page numbers keep matching.

    Refuses a document longer than max_pages (instead of reading part of it)
    and raises OcrError when any page fails or no page has text.
    """
    pages = list(pages)
    if len(pages) > max_pages:
        raise OcrError(
            f"This PDF has {len(pages)} pages and the OCR limit is {max_pages} (OCR_MAX_PAGES). "
            "Split it into smaller files."
        )
    out: list[str] = []
    for number, page in enumerate(pages, start=1):
        jpeg = prepare(page)
        out.append("" if jpeg is None else _read_page(chat, jpeg, number, sleep, retry_wait))
    if not any(out):
        raise OcrError("I could not find any text on the scanned pages.")
    return out


def ocr_pdf_to_text_file(pdf_path: str, out_dir: str, name: str, chat, *, max_pages: int) -> str:
    """OCR `pdf_path` and write the text into out_dir; return the new file's name."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001 - encrypted, truncated or not a PDF
        raise OcrError(f"could not open the PDF ({exc})") from exc
    texts = ocr_pages(pages, chat, max_pages=max_pages)
    new_name = ocr_name(name)
    with open(os.path.join(out_dir, new_name), "w", encoding="utf-8") as f:
        f.write(PAGE_BREAK.join(texts))
    return new_name
