import os
import tempfile
import unittest
from unittest import mock

from test_docx import make_docx, p

from src import docstore
from src.corpus import fingerprint
from src.docstore import DocStoreError


class TestSafeFilename(unittest.TestCase):
    def test_strips_directories_and_traversal(self):
        self.assertEqual(docstore.safe_filename("../../etc/passwd.md"), "passwd.md")
        self.assertEqual(docstore.safe_filename("C:\\Users\\me\\guide.pdf"), "guide.pdf")

    def test_hidden_and_odd_characters(self):
        self.assertEqual(docstore.safe_filename(".env.txt"), "env.txt")
        self.assertEqual(docstore.safe_filename("my guide (v2)?.docx"), "my guide _v2__.docx")

    def test_unicode_names_are_kept(self):
        self.assertEqual(docstore.safe_filename("راهنما.pdf"), "راهنما.pdf")

    def test_rejects_unsupported_empty_and_example(self):
        for bad in ("archive.zip", "noext", "", None, "...", "faq.example.md", "old.doc"):
            with self.subTest(bad=bad), self.assertRaises(DocStoreError):
                docstore.safe_filename(bad)

    def test_long_names_keep_their_extension(self):
        name = docstore.safe_filename("a" * 300 + ".pdf")
        self.assertTrue(name.endswith(".pdf"))
        self.assertLessEqual(len(name), docstore.MAX_NAME_CHARS)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class TestDocStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.docs = os.path.join(self.root, "docs")
        os.makedirs(self.docs)
        self.incoming = os.path.join(self.root, "incoming")
        os.makedirs(self.incoming)

    def tearDown(self):
        self.tmp.cleanup()

    def incoming_file(self, name, data):
        path = os.path.join(self.incoming, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def put(self, name, text="## Q?\nAnswer text."):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    # -- validate -------------------------------------------------------
    def test_validate_markdown_and_docx(self):
        md = self.incoming_file("faq.md", b"## Hours?\nOpen 9-6.\n\n## Book?\nUse /book.")
        self.assertEqual(docstore.validate_upload(md, "faq.md"), 2)
        dx = os.path.join(self.incoming, "g.docx")
        make_docx(dx, p("Leave", "Heading1") + p("25 days."))
        self.assertEqual(docstore.validate_upload(dx, "g.docx"), 1)

    def test_validate_refuses_empty_unreadable_and_huge(self):
        empty = self.incoming_file("e.txt", b"")
        with self.assertRaisesRegex(DocStoreError, "empty"):
            docstore.validate_upload(empty, "e.txt")
        blank = self.incoming_file("b.txt", b"   \n  ")
        with self.assertRaisesRegex(DocStoreError, "could not read any text"):
            docstore.validate_upload(blank, "b.txt")
        fake_pdf = self.incoming_file("s.pdf", b"%PDF-1.4 not really")
        with self.assertRaisesRegex(DocStoreError, "scanned"):
            docstore.validate_upload(fake_pdf, "s.pdf")
        big = self.incoming_file("big.txt", b"x" * 50)
        with mock.patch.object(docstore, "MAX_UPLOAD_BYTES", 10):
            with self.assertRaisesRegex(DocStoreError, "too large"):
                docstore.validate_upload(big, "big.txt")

    # -- save / rollback ------------------------------------------------
    def test_save_new_then_replace_returns_previous(self):
        src = self.incoming_file("a.md", b"## One?\nFirst.")
        final, previous = docstore.save_upload(src, self.docs, "a.md")
        self.assertIsNone(previous)
        self.assertEqual(read_bytes(final), b"## One?\nFirst.")
        src2 = self.incoming_file("a2.md", b"## One?\nSecond.")
        final2, previous2 = docstore.save_upload(src2, self.docs, "a.md")
        self.assertEqual(previous2, b"## One?\nFirst.")
        self.assertEqual(read_bytes(final2), b"## One?\nSecond.")
        self.assertEqual(os.listdir(self.docs), ["a.md"])  # no temp leftovers

    def test_rollback_restores_or_removes(self):
        src = self.incoming_file("a.md", b"new")
        final, previous = docstore.save_upload(src, self.docs, "a.md")
        docstore.rollback_upload(final, previous)
        self.assertFalse(os.path.exists(final))
        self.put("b.md", "old")
        final_b, prev_b = docstore.save_upload(src, self.docs, "b.md")
        docstore.rollback_upload(final_b, prev_b)
        self.assertEqual(read_bytes(final_b).decode(), "old")

    def test_temp_upload_file_does_not_change_the_fingerprint(self):
        self.put("a.md")
        before = fingerprint(self.docs)
        with open(os.path.join(self.docs, ".upload-abc"), "wb") as f:
            f.write(b"partial")
        self.assertEqual(before, fingerprint(self.docs))

    # -- list / delete --------------------------------------------------
    def test_list_skips_hidden_examples_chroma_and_other_types(self):
        self.put("a.md")
        self.put("faq.example.md")
        self.put(".hidden.md")
        self.put("~$lock.docx")
        self.put("photo.png")
        os.makedirs(os.path.join(self.docs, "chroma"))
        with open(os.path.join(self.docs, "chroma", "x.txt"), "w") as f:
            f.write("index")
        os.makedirs(os.path.join(self.docs, "sub"))
        with open(os.path.join(self.docs, "sub", "b.txt"), "w") as f:
            f.write("nested")
        listed = docstore.list_documents(self.docs, (os.path.join(self.docs, "chroma"),))
        self.assertEqual([rel for rel, _ in listed], ["a.md", os.path.join("sub", "b.txt")])

    def test_delete_resolves_case_insensitively_and_returns_bytes(self):
        self.put("Guide.md", "## A?\nx")
        self.put("other.md")
        rel, data = docstore.delete_document(self.docs, "guide.MD")
        self.assertEqual(rel, "Guide.md")
        self.assertEqual(data, b"## A?\nx")
        self.assertFalse(os.path.exists(os.path.join(self.docs, "Guide.md")))

    def test_delete_refuses_paths_outside_and_unknown_names(self):
        self.put("a.md")
        self.put("b.md")
        outside = os.path.join(self.root, "secret.txt")
        with open(outside, "w") as f:
            f.write("secret")
        for bad in ("../secret.txt", outside, "nope.md", ""):
            with self.subTest(bad=bad), self.assertRaises(DocStoreError):
                docstore.delete_document(self.docs, bad)
        self.assertTrue(os.path.exists(outside))

    def test_delete_refuses_the_last_document(self):
        self.put("only.md")
        with self.assertRaisesRegex(DocStoreError, "only document"):
            docstore.delete_document(self.docs, "only.md")
        self.assertTrue(os.path.exists(os.path.join(self.docs, "only.md")))

    def test_restore_document(self):
        docstore.restore_document(self.docs, "back.md", b"hello")
        self.assertEqual(read_bytes(os.path.join(self.docs, "back.md")), b"hello")

    def test_format_size(self):
        self.assertEqual(docstore.format_size(500), "500 B")
        self.assertEqual(docstore.format_size(2048), "2 KB")
        self.assertEqual(docstore.format_size(3 * 1024 * 1024), "3.0 MB")


if __name__ == "__main__":
    unittest.main()
