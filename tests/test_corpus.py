import os
import tempfile
import unittest
from unittest import mock

from src.corpus import Chunk, fingerprint, load_documents, split_chunks


class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_loads_md_and_txt_skips_examples(self):
        self._write("faq.md", "## Hours?\nWe are open 9-6.")
        self._write("notes.txt", "Delivery takes 2 days.")
        self._write("faq.example.md", "## Example?\nNot real.")
        docs = load_documents(self.dir)
        self.assertEqual(len(docs), 2)
        self.assertEqual({d.source for d in docs}, {"faq.md", "notes.txt"})

    def test_markdown_splits_per_section(self):
        self._write(
            "faq.md",
            "# Title\n\n## Hours?\nWe are open 9-6.\n\n## Booking?\nSend /book.\n",
        )
        docs = load_documents(self.dir)
        self.assertEqual(len(docs), 3)
        self.assertIn("## Hours?", docs[1].text)
        self.assertIn("## Booking?", docs[2].text)

    def test_loads_nested_dirs(self):
        self._write("guides/shipping.md", "Shipping is free over $50.")
        self.assertEqual(len(load_documents(self.dir)), 1)

    def test_empty_dir_loads_nothing(self):
        self.assertEqual(load_documents(self.dir), [])

    def test_unreadable_pdf_is_skipped_not_fatal(self):
        # Hide pypdf: a PDF must be skipped with a warning, other docs load.
        import sys

        self._write("faq.md", "## Hours?\nWe are open 9-6.")
        self._write("guide.pdf", "%PDF-1.4 fake")
        with mock.patch.dict(sys.modules, {"pypdf": None}):
            docs = load_documents(self.dir)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].source, "faq.md")

    def test_split_short_text_untouched(self):
        chunks = split_chunks([Chunk(text="short", source="a.md")], chunk_chars=800)
        self.assertEqual([c.text for c in chunks], ["short"])

    def test_split_long_text_stays_within_limit(self):
        text = ("Sentence one. " * 100) + "\n\n" + ("Sentence two. " * 100)
        chunks = split_chunks([Chunk(text=text, source="a.md")], chunk_chars=200, overlap=20)
        self.assertTrue(len(chunks) > 1)
        self.assertTrue(all(len(c.text) <= 200 for c in chunks))
        self.assertTrue(all(c.text for c in chunks))
        # Content is preserved across chunks (allowing for overlap).
        self.assertIn("Sentence one", chunks[0].text)
        self.assertIn("Sentence two", chunks[-1].text)

    def test_split_chunks_terminates_with_large_overlap(self):
        # overlap close to chunk_chars must still make forward progress.
        text = "Sentence one. " * 200
        chunks = split_chunks([Chunk(text=text, source="a.md")], chunk_chars=100, overlap=99)
        self.assertTrue(chunks)
        self.assertTrue(all(len(c.text) <= 100 for c in chunks))

    def test_fingerprint_ignores_logs_and_examples(self):
        self._write("a.md", "hello")
        first = fingerprint(self.dir)
        self._write("questions.log", '{"question": "x?"}\n')
        self._write("faq.example.md", "example")
        self.assertEqual(fingerprint(self.dir), first)

    def test_fingerprint_changes_when_docs_change(self):
        self._write("a.md", "hello")
        first = fingerprint(self.dir)
        self._write("b.md", "world")
        second = fingerprint(self.dir)
        self.assertNotEqual(first, second)
        self.assertEqual(fingerprint(self.dir), second)


if __name__ == "__main__":
    unittest.main()
