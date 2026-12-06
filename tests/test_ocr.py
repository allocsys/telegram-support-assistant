"""OCR for scanned PDFs. Stdlib-only tests use fakes; the end-to-end test needs
pypdf and Pillow and is skipped without them."""
import base64
import json
import os
import tempfile
import unittest

from src.config import load_config
from src.corpus import load_documents
from src.docstore import NoTextError, validate_upload
from src.llm import make_cascade_chat
from src.ocr import OcrError, ocr_name, ocr_pages, ocr_pdf_to_text_file

try:
    import pypdf  # noqa: F401
    from PIL import Image

    HAVE_IMAGING = True
except ImportError:
    HAVE_IMAGING = False


def fake_chat(replies):
    """Chat double: returns/raises the queued replies in order; records calls."""
    calls = []

    def chat(prompt, *, image=None, max_output_tokens=None, timeout_s=None):
        calls.append({"image": image, "max_output_tokens": max_output_tokens})
        reply = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply

    chat.calls = calls
    return chat


def prepare_all(page):
    return None if page is None else b"jpeg-bytes"


class TestOcrPages(unittest.TestCase):
    def test_reads_each_page_and_keeps_blank_pages_in_place(self):
        chat = fake_chat(["first page", "[NO TEXT]", "third page"])
        out = ocr_pages(["a", "b", "c"], chat, max_pages=10, prepare=prepare_all)
        self.assertEqual(out, ["first page", "", "third page"])
        self.assertEqual(chat.calls[0]["image"], ("image/jpeg", b"jpeg-bytes"))

    def test_page_without_a_usable_image_is_skipped_without_a_call(self):
        chat = fake_chat(["only page"])
        out = ocr_pages(["a", None], chat, max_pages=10, prepare=prepare_all)
        self.assertEqual(out, ["only page", ""])
        self.assertEqual(len(chat.calls), 1)

    def test_failed_call_is_retried_after_a_pause(self):
        chat = fake_chat([RuntimeError("quota"), "recovered"])
        sleeps = []
        out = ocr_pages(["a"], chat, max_pages=10, prepare=prepare_all, sleep=sleeps.append, retry_wait=7)
        self.assertEqual(out, ["recovered"])
        self.assertEqual(sleeps, [7])

    def test_gives_up_after_the_attempts_and_names_the_page(self):
        chat = fake_chat([RuntimeError("429 quota")])
        with self.assertRaisesRegex(OcrError, "page 1.*Nothing was saved"):
            ocr_pages(["a"], chat, max_pages=10, prepare=prepare_all, sleep=lambda s: None)
        self.assertEqual(len(chat.calls), 4)

    def test_document_over_the_page_limit_is_refused_without_any_call(self):
        chat = fake_chat(["x"])
        with self.assertRaisesRegex(OcrError, "OCR_MAX_PAGES"):
            ocr_pages(["a", "b", "c"], chat, max_pages=2, prepare=prepare_all)
        self.assertEqual(chat.calls, [])

    def test_no_text_anywhere_is_an_error(self):
        chat = fake_chat(["[NO TEXT]"])
        with self.assertRaisesRegex(OcrError, "any text"):
            ocr_pages(["a"], chat, max_pages=10, prepare=prepare_all)

    def test_form_feed_in_model_text_cannot_break_page_numbers(self):
        out = ocr_pages(["a"], fake_chat(["one\ftwo"]), max_pages=10, prepare=prepare_all)
        self.assertEqual(out, ["one two"])


class TestOcrFilesAndLoading(unittest.TestCase):
    def test_ocr_name_and_length_limit(self):
        self.assertEqual(ocr_name("Manual.pdf"), "Manual.ocr.txt")
        self.assertLessEqual(len(ocr_name("x" * 300 + ".pdf")), 100)

    def test_ocr_text_file_loads_page_by_page_cited_as_the_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "guide.ocr.txt"), "w", encoding="utf-8") as f:
                f.write("page one\fpage two is blank next\f\fpage four")
            chunks = load_documents(tmp)
        self.assertEqual([(c.source, c.page) for c in chunks], [("guide.pdf", 1), ("guide.pdf", 2), ("guide.pdf", 4)])
        self.assertEqual(chunks[0].label(), "guide.pdf, p. 1")

    def test_blank_upload_raises_no_text_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blank.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("   \n")
            with self.assertRaises(NoTextError):
                validate_upload(path, "blank.txt")

    def test_ocr_max_pages_config(self):
        self.assertEqual(load_config({"BOT_TOKEN": "t"}).ocr_max_pages, 30)
        self.assertEqual(load_config({"BOT_TOKEN": "t", "OCR_MAX_PAGES": "0"}).ocr_max_pages, 0)
        with self.assertRaises(ValueError):
            load_config({"BOT_TOKEN": "t", "OCR_MAX_PAGES": "-1"})


class TestGeminiImageRequest(unittest.TestCase):
    def _chat(self, openai_chat=None):
        sent = []

        def http_post(url, headers, body, timeout):
            sent.append((json.loads(body), timeout))
            return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": "read text"}]}}]})

        chat = make_cascade_chat(
            gemini_keys=["k"], gemini_models=["m"], openai_chat=openai_chat, http_post=http_post,
            timeout_s=20.0, max_output_tokens=2048,
        )
        return chat, sent

    def test_image_is_sent_as_inline_data_before_the_prompt_with_overrides(self):
        chat, sent = self._chat()
        self.assertEqual(chat("transcribe", image=("image/jpeg", b"\xff\xd8abc"), max_output_tokens=8192, timeout_s=60.0), "read text")
        body, timeout = sent[0]
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[0]["inlineData"]["mimeType"], "image/jpeg")
        self.assertEqual(base64.b64decode(parts[0]["inlineData"]["data"]), b"\xff\xd8abc")
        self.assertEqual(parts[1], {"text": "transcribe"})
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 8192)
        self.assertEqual(timeout, 60.0)

    def test_plain_calls_keep_the_defaults_and_send_no_image(self):
        chat, sent = self._chat()
        chat("hello")
        body, timeout = sent[0]
        self.assertEqual(body["contents"][0]["parts"], [{"text": "hello"}])
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 2048)
        self.assertEqual(timeout, 20.0)

    def test_image_calls_never_fall_back_to_text_only_openai(self):
        def failing_http(url, headers, body, timeout):
            return 500, json.dumps({"error": {"message": "boom"}})

        openai_calls = []
        chat = make_cascade_chat(
            gemini_keys=["k"], gemini_models=["m"], openai_chat=lambda p: openai_calls.append(p) or "openai",
            http_post=failing_http,
        )
        with self.assertRaises(RuntimeError):
            chat("transcribe", image=("image/jpeg", b"x"))
        self.assertEqual(openai_calls, [])
        self.assertEqual(chat("plain"), "openai")  # text calls still fall back


@unittest.skipUnless(HAVE_IMAGING, "pypdf and Pillow not installed")
class TestScannedPdfEndToEnd(unittest.TestCase):
    def test_image_only_pdf_becomes_a_cited_ocr_text_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = os.path.join(tmp, "scan.pdf")
            first = Image.new("RGB", (600, 800), "white")
            first.save(pdf, "PDF", save_all=True, append_images=[Image.new("RGB", (600, 800), "white")])
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            chat = fake_chat(["Opening hours: 9 to 6", "Closed on Sunday"])
            name = ocr_pdf_to_text_file(pdf, out_dir, "scan.pdf", chat, max_pages=5)
            self.assertEqual(name, "scan.ocr.txt")
            self.assertEqual(len(chat.calls), 2)
            mime, data = chat.calls[0]["image"]
            self.assertEqual(mime, "image/jpeg")
            self.assertTrue(data.startswith(b"\xff\xd8"))  # a real JPEG went to Gemini
            chunks = load_documents(out_dir)
        self.assertEqual([(c.source, c.page, c.text) for c in chunks],
                         [("scan.pdf", 1, "Opening hours: 9 to 6"), ("scan.pdf", 2, "Closed on Sunday")])

    def test_unreadable_pdf_is_an_ocr_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.pdf")
            with open(bad, "wb") as f:
                f.write(b"not a pdf")
            with self.assertRaises(OcrError):
                ocr_pdf_to_text_file(bad, tmp, "bad.pdf", fake_chat(["x"]), max_pages=5)


if __name__ == "__main__":
    unittest.main()
