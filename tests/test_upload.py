"""Handler tests for admin document upload, /docs and /deldoc. Skipped when
python-telegram-bot isn't installed (the stdlib-only CI job)."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import telegram  # noqa: F401

    TELEGRAM = True
except ImportError:
    TELEGRAM = False

if TELEGRAM:
    import main as bot_main
    from src.config import load_config
    from src.rag import FAQBot

ADMIN = 123


class FakeDocument:
    def __init__(self, file_name, file_size=100, file_id="f1"):
        self.file_name = file_name
        self.file_size = file_size
        self.file_id = file_id


class FakeMessage:
    def __init__(self, user_id=ADMIN, document=None):
        self.chat = SimpleNamespace(type="private")
        self.from_user = SimpleNamespace(id=user_id)
        self.document = document
        self.sent = []

    async def reply_text(self, text, reply_markup=None):
        self.sent.append(text)
        return SimpleNamespace(message_id=len(self.sent))


class FakeTgFile:
    def __init__(self, data):
        self.data = data

    async def download_to_drive(self, path):
        with open(path, "wb") as f:
            f.write(self.data)


class FakeBot:
    username = "docsbot"
    id = 999

    def __init__(self):
        self.files = {}

    async def get_file(self, file_id):
        return FakeTgFile(self.files[file_id])


class FakeUpdate:
    def __init__(self, message):
        self.message = message
        self.effective_message = message
        self.effective_user = message.from_user


class FakeContext:
    def __init__(self, app, args=None):
        self.application = app
        self.bot = FakeBot()
        self.args = args or []


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestUpload(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy_patch = mock.patch.dict(
            os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"}
        )
        self._proxy_patch.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write("## What are your opening hours?\nWe are open 9am to 6pm.\n")
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "ADMIN_IDS": str(ADMIN),
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)
        self.app = bot_main.create_application(self.config, self.faq_bot)

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    async def upload(self, name, data, user_id=ADMIN, size=None):
        ctx = FakeContext(self.app)
        ctx.bot.files["f1"] = data
        msg = FakeMessage(user_id, FakeDocument(name, size if size is not None else len(data)))
        await bot_main.on_document(FakeUpdate(msg), ctx)
        return msg

    async def test_admin_upload_adds_document_and_bot_answers_from_it(self):
        msg = await self.upload("returns.md", b"## Can I return an item?\nReturns are accepted within 14 days.")
        self.assertIn("Added returns.md", msg.sent[0])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "returns.md")))
        ans = self.faq_bot.answer("can I return an item within 14 days?")
        self.assertIn("14 days", ans.text)

    async def test_upload_with_same_name_replaces(self):
        await self.upload("returns.md", b"## Returns?\nWithin 14 days.")
        msg = await self.upload("returns.md", b"## Returns?\nWithin 30 days.")
        self.assertIn("Replaced returns.md", msg.sent[0])
        self.assertIn("30 days", self.faq_bot.answer("returns?").text)

    async def test_non_admin_upload_is_refused_with_hint(self):
        msg = await self.upload("evil.md", b"## X?\nY.", user_id=7)
        self.assertEqual(msg.sent, ["Please send your question as text — I answer from the documents."])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "evil.md")))

    async def test_unsupported_type_unreadable_and_oversized_are_refused(self):
        msg = await self.upload("tool.exe", b"MZ")
        self.assertIn("Unsupported file type", msg.sent[0])
        msg = await self.upload("scan.pdf", b"%PDF-1.4 nothing")
        self.assertIn("Not added", msg.sent[0])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "scan.pdf")))
        msg = await self.upload("huge.txt", b"x", size=50 * 1024 * 1024)
        self.assertIn("too large", msg.sent[0])
        self.assertEqual(sorted(os.listdir(self.dir))[0:1], ["faq.md"])

    async def test_failed_reload_rolls_the_file_back(self):
        with mock.patch.object(self.faq_bot, "reload", side_effect=[RuntimeError("boom"), 1]):
            msg = await self.upload("new.md", b"## A?\nB.")
        self.assertIn("nothing changed", msg.sent[0])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "new.md")))

    async def test_filename_is_sanitized(self):
        msg = await self.upload("../../x/evil name.md", b"## A?\nB.")
        self.assertIn("Added evil name.md", msg.sent[0])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "evil name.md")))

    async def test_docs_lists_and_requires_admin(self):
        await self.upload("extra.txt", b"Some notes.")
        msg = FakeMessage()
        await bot_main.docs_command(FakeUpdate(msg), FakeContext(self.app))
        self.assertIn("faq.md", msg.sent[0])
        self.assertIn("extra.txt", msg.sent[0])
        other = FakeMessage(user_id=7)
        await bot_main.docs_command(FakeUpdate(other), FakeContext(self.app))
        self.assertEqual(other.sent, ["Only admins can manage the documents."])

    async def test_deldoc_removes_and_reloads(self):
        await self.upload("extra.txt", b"Parking is free on Sundays.")
        msg = FakeMessage()
        await bot_main.deldoc_command(FakeUpdate(msg), FakeContext(self.app, ["EXTRA.txt"]))
        self.assertIn("Deleted extra.txt", msg.sent[0])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "extra.txt")))
        self.assertNotIn("extra.txt", {c.source for c in self.faq_bot.chunks})

    async def test_deldoc_refusals(self):
        msg = FakeMessage(user_id=7)
        await bot_main.deldoc_command(FakeUpdate(msg), FakeContext(self.app, ["faq.md"]))
        self.assertEqual(msg.sent, ["Only admins can manage the documents."])
        msg = FakeMessage()
        await bot_main.deldoc_command(FakeUpdate(msg), FakeContext(self.app, ["faq.md"]))
        self.assertIn("only document", msg.sent[0])
        msg = FakeMessage()
        await bot_main.deldoc_command(FakeUpdate(msg), FakeContext(self.app, ["../../etc/passwd"]))
        self.assertIn("No document named", msg.sent[0])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "faq.md")))

    async def test_deldoc_failed_reload_restores_file(self):
        await self.upload("extra.txt", b"Parking is free.")
        with mock.patch.object(self.faq_bot, "reload", side_effect=RuntimeError("boom")):
            msg = FakeMessage()
            await bot_main.deldoc_command(FakeUpdate(msg), FakeContext(self.app, ["extra.txt"]))
        self.assertIn("kept the file", msg.sent[0])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "extra.txt")))
    async def test_upload_and_deldoc_clear_memory_and_screens(self):
        with mock.patch.object(bot_main, "_clear_memory") as clear_memory, mock.patch.object(
            bot_main, "_invalidate_screens"
        ) as invalidate:
            await self.upload("extra.txt", b"Parking is free on Sundays.")
            self.assertEqual(clear_memory.call_count, 1)
            self.assertEqual(invalidate.call_count, 1)
            await bot_main.deldoc_command(FakeUpdate(FakeMessage()), FakeContext(self.app, ["extra.txt"]))
            self.assertEqual(clear_memory.call_count, 2)
            self.assertEqual(invalidate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
