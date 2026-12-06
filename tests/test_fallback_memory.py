"""A fallback ("not in the documents") reply must not become follow-up
memory; a real answer must. Skipped when python-telegram-bot isn't installed,
like the other handler tests."""
import os
import tempfile
import unittest
from types import SimpleNamespace

try:
    import telegram  # noqa: F401

    TELEGRAM = True
except ImportError:
    TELEGRAM = False

if TELEGRAM:
    import main as bot_main
    from src.config import load_config
    from src.rag import FAQBot


class FakeMessage:
    def __init__(self, text, user_id=1):
        self.text = text
        self.chat = SimpleNamespace(type="private", id=user_id)
        self.from_user = SimpleNamespace(id=user_id)
        self.reply_to_message = None
        self.sent = []

    async def reply_text(self, text, reply_markup=None):
        self.sent.append(text)
        return SimpleNamespace(message_id=len(self.sent))


class SpyMemory:
    def __init__(self):
        self.remembered = []

    def recall(self, key):
        return None

    def remember(self, key, question, answer):
        self.remembered.append((key, question, answer))


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestFallbackMemory(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        with open(os.path.join(d, "faq.md"), "w", encoding="utf-8") as f:
            f.write(
                "## What are your opening hours?\n"
                "We are open from 9am to 6pm, Monday to Friday.\n\n"
                "## How do I book?\n"
                "Send /book in this chat and pick a time.\n"
            )
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": d,
            "QUESTIONS_LOG": os.path.join(d, "questions.log"),
            "UNANSWERED_LOG": os.path.join(d, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(d, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_fallback_is_not_remembered(self):
        memory = SpyMemory()
        msg = FakeMessage("zzqx wvut plorb?")
        await bot_main._answer_and_send(
            msg, self.config, self.faq_bot, msg.text, user_id=1, chat_id=1, memory=memory
        )
        self.assertEqual(len(msg.sent), 1, "the user still gets the fallback reply")
        self.assertEqual(memory.remembered, [])

    async def test_real_answer_is_remembered(self):
        memory = SpyMemory()
        msg = FakeMessage("when are you open?")
        await bot_main._answer_and_send(
            msg, self.config, self.faq_bot, msg.text, user_id=1, chat_id=1, memory=memory
        )
        self.assertIn("9am to 6pm", msg.sent[0])
        self.assertEqual(len(memory.remembered), 1)
        self.assertEqual(memory.remembered[0][1], "when are you open?")


if __name__ == "__main__":
    unittest.main()
