"""Dependency-free reader for Word (.docx) documents.

A .docx is a zip archive; the text lives in word/document.xml. Reading it
with the standard library (zipfile + ElementTree) keeps the bot's install
unchanged and avoids pulling in another package.

read_docx() returns a list of sections (heading, body text). The text keeps
paragraph breaks, bullet markers and table rows ("cell | cell"), so answers
read naturally. Headings are detected from the paragraph style (Title,
Heading 1-9, also localized style names via styles.xml) or an outline level.
Text before the first heading is returned as a section with no heading.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Guard against zip bombs: a real document.xml is far below this.
MAX_XML_BYTES = 50 * 1024 * 1024

_HEADING_NAME = re.compile(r"^(heading\s*\d+|title|subtitle)$", re.IGNORECASE)
_LIST_NAME = re.compile(r"^list(\s|$)", re.IGNORECASE)  # "List Bullet", "List Number"...


class DocxError(Exception):
    """The file is not a readable .docx."""


def _read_member(zf: zipfile.ZipFile, name: str, required: bool) -> bytes | None:
    """Read one XML part of the .docx zip, refusing parts over MAX_XML_BYTES (zip-bomb guard)."""
    try:
        info = zf.getinfo(name)
    except KeyError:
        if required:
            raise DocxError(f"missing {name}: not a valid .docx") from None
        return None
    if info.file_size > MAX_XML_BYTES:
        raise DocxError(f"{name} is too large")
    return zf.read(info)


def _style_ids(styles_xml: bytes | None) -> tuple[set[str], set[str]]:
    """(heading style IDs, list style IDs), matched on the style's display name."""
    headings: set[str] = set()
    lists: set[str] = set()
    if not styles_xml:
        return headings, lists
    try:
        root = ET.fromstring(styles_xml)
    except ET.ParseError:
        return headings, lists
    for style in root.iter(f"{W}style"):
        name_el = style.find(f"{W}name")
        sid = style.get(f"{W}styleId")
        if not sid or name_el is None:
            continue
        name = name_el.get(f"{W}val", "")
        if _HEADING_NAME.match(name):
            headings.add(sid)
        elif _LIST_NAME.match(name):
            lists.add(sid)
    return headings, lists


def _run_text(el: ET.Element) -> str:
    """Text of a paragraph (or any container), honouring tabs and breaks."""
    parts: list[str] = []
    for node in el.iter():
        if node.tag == f"{W}t":
            parts.append(node.text or "")
        elif node.tag == f"{W}tab":
            parts.append("\t")
        elif node.tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
    return "".join(parts)


def _is_heading(p: ET.Element, heading_ids: set[str]) -> bool:
    """True when a paragraph is a heading, by its style (named or defined in styles.xml) or its outline level."""
    ppr = p.find(f"{W}pPr")
    if ppr is None:
        return False
    style = ppr.find(f"{W}pStyle")
    if style is not None:
        sid = style.get(f"{W}val", "")
        if sid in heading_ids or _HEADING_NAME.match(sid.replace("-", " ")):
            return True
    outline = ppr.find(f"{W}outlineLvl")
    if outline is not None:
        try:
            return int(outline.get(f"{W}val", "9")) < 9
        except ValueError:
            return False
    return False


def _is_list_item(p: ET.Element, list_ids: set[str]) -> bool:
    """True when a paragraph is a list item, by numbering properties or a list style."""
    ppr = p.find(f"{W}pPr")
    if ppr is None:
        return False
    if ppr.find(f"{W}numPr") is not None:
        return True
    style = ppr.find(f"{W}pStyle")
    return style is not None and style.get(f"{W}val", "") in list_ids


def _walk(container: ET.Element):
    """Yield body-level paragraphs and tables, descending into content controls."""
    for child in container:
        if child.tag in (f"{W}p", f"{W}tbl"):
            yield child
        elif child.tag == f"{W}sdt":
            content = child.find(f"{W}sdtContent")
            if content is not None:
                yield from _walk(content)


def _table_text(tbl: ET.Element) -> str:
    """A table as plain text: one line per non-empty row, cells joined with ' | '."""
    rows: list[str] = []
    for tr in tbl.iter(f"{W}tr"):
        cells = []
        for tc in tr.findall(f"{W}tc"):
            cell = " ".join(_run_text(p).strip() for p in tc.iter(f"{W}p"))
            cells.append(" ".join(cell.split()))
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def read_docx(path: str) -> list[tuple[str | None, str]]:
    """Return [(heading or None, body text)] sections in document order."""
    try:
        with zipfile.ZipFile(path) as zf:
            doc_xml = _read_member(zf, "word/document.xml", required=True)
            styles_xml = _read_member(zf, "word/styles.xml", required=False)
    except zipfile.BadZipFile as exc:
        raise DocxError("not a valid .docx (bad zip archive)") from exc
    try:
        root = ET.fromstring(doc_xml)
    except ET.ParseError as exc:
        raise DocxError(f"unreadable document.xml: {exc}") from exc

    body = root.find(f"{W}body")
    if body is None:
        return []
    heading_ids, list_ids = _style_ids(styles_xml)

    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for el in _walk(body):
        if el.tag == f"{W}tbl":
            text = _table_text(el)
            if text:
                sections[-1][1].append(text)
            continue
        text = _run_text(el).strip()
        if not text:
            continue
        if _is_heading(el, heading_ids):
            sections.append((" ".join(text.split()), []))
            continue
        if _is_list_item(el, list_ids):
            text = f"- {text}"
        sections[-1][1].append(text)

    return [
        (heading, "\n".join(lines).strip())
        for heading, lines in sections
        if heading or lines
    ]
