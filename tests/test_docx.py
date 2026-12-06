import os
import tempfile
import unittest
import zipfile

from src.corpus import fingerprint, load_documents, split_chunks
from src.docxdoc import DocxError, read_docx

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

STYLES = (
    f'<w:styles {NS}>'
    '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>'
    '<w:style w:type="paragraph" w:styleId="Kopf"><w:name w:val="Heading 2"/></w:style>'
    '<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/></w:style>'
    '</w:styles>'
)


def p(text, style=None, bullet=False):
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if bullet:
        ppr += '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
    ppr = f"<w:pPr>{ppr}</w:pPr>" if ppr else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'


def table(rows):
    out = "<w:tbl>"
    for row in rows:
        out += "<w:tr>" + "".join(f"<w:tc>{p(c)}</w:tc>" for c in row) + "</w:tr>"
    return out + "</w:tbl>"


def make_docx(path, body, styles=STYLES):
    xml = f'<?xml version="1.0"?><w:document {NS}><w:body>{body}</w:body></w:document>'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml)
        if styles:
            zf.writestr("word/styles.xml", styles)


class TestDocx(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name="guide.docx"):
        return os.path.join(self.dir, name)

    def test_splits_by_heading_and_keeps_intro(self):
        make_docx(
            self.path(),
            p("Welcome to the guide.")
            + p("Hours", "Heading1") + p("We are open 9-6.")
            + p("Returns", "Heading1") + p("Within 14 days."),
        )
        self.assertEqual(
            read_docx(self.path()),
            [
                (None, "Welcome to the guide."),
                ("Hours", "We are open 9-6."),
                ("Returns", "Within 14 days."),
            ],
        )

    def test_localized_heading_style_resolved_via_styles_xml(self):
        make_docx(self.path(), p("Versand", "Kopf") + p("Free over 50."))
        self.assertEqual(read_docx(self.path()), [("Versand", "Free over 50.")])

    def test_bullets_and_tables(self):
        make_docx(
            self.path(),
            p("Prices", "Heading1")
            + p("Basic", bullet=True)
            + table([["Plan", "Cost"], ["Basic", "$5"]]),
        )
        (_, body), = read_docx(self.path())
        self.assertIn("- Basic", body)
        self.assertIn("Plan | Cost", body)
        self.assertIn("Basic | $5", body)

    def test_list_style_paragraph_is_a_bullet(self):
        make_docx(self.path(), p("Fast delivery", "ListBullet"))
        self.assertEqual(read_docx(self.path()), [(None, "- Fast delivery")])

    def test_content_controls_are_read(self):
        make_docx(self.path(), f"<w:sdt><w:sdtContent>{p('Inside a control.')}</w:sdtContent></w:sdt>")
        self.assertEqual(read_docx(self.path()), [(None, "Inside a control.")])

    def test_not_a_docx_raises(self):
        with open(self.path(), "wb") as f:
            f.write(b"not a zip")
        with self.assertRaises(DocxError):
            read_docx(self.path())

    def test_zip_without_document_xml_raises(self):
        with zipfile.ZipFile(self.path(), "w") as zf:
            zf.writestr("hello.txt", "x")
        with self.assertRaises(DocxError):
            read_docx(self.path())

    def test_loader_chunks_with_heading_and_source(self):
        os.makedirs(os.path.dirname(self.path("hr/policy.docx")), exist_ok=True)
        make_docx(self.path("hr/policy.docx"), p("Leave", "Heading1") + p("25 days per year."))
        docs = load_documents(self.dir)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].source, os.path.join("hr", "policy.docx"))
        self.assertTrue(docs[0].text.startswith("## Leave\n"))
        self.assertIn("25 days", docs[0].text)
        self.assertIsNone(docs[0].page)

    def test_broken_docx_is_skipped_not_fatal(self):
        with open(self.path("broken.docx"), "wb") as f:
            f.write(b"garbage")
        with open(self.path("faq.md"), "w", encoding="utf-8") as f:
            f.write("## Hours?\nOpen 9-6.")
        docs = load_documents(self.dir)
        self.assertEqual({d.source for d in docs}, {"faq.md"})

    def test_word_lock_files_and_old_doc_ignored(self):
        make_docx(self.path("~$guide.docx"), p("lock file"))
        with open(self.path("old.doc"), "wb") as f:
            f.write(b"\xd0\xcf\x11\xe0")
        make_docx(self.path(), p("Real content."))
        docs = load_documents(self.dir)
        self.assertEqual([d.source for d in docs], ["guide.docx"])

    def test_long_section_is_split_for_retrieval(self):
        long_text = ". ".join(f"Sentence number {i}" for i in range(200))
        make_docx(self.path(), p("Big", "Heading1") + p(long_text))
        chunks = split_chunks(load_documents(self.dir))
        self.assertGreater(len(chunks), 1)

    def test_fingerprint_changes_when_docx_changes(self):
        make_docx(self.path(), p("One."))
        before = fingerprint(self.dir)
        make_docx(self.path(), p("One. Two. Three, more text here."))
        self.assertNotEqual(before, fingerprint(self.dir))


if __name__ == "__main__":
    unittest.main()
