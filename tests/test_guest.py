"""Guest chat mode (Bot API 10.0). Skipped when python-telegram-bot isn't installed."""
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
    from src.analytics import _monthly_path, read_jsonl
    from src.commands import DailyCap, RateLimiter
    from src.config import load_config
    from src.rag import FAQBot


class GuestBot:
    """Stands in for the Telegram bot: records answerGuestQuery and editMessageText calls."""

    username = "faqbot"
    id = 999

    def __init__(self, fail=False, fail_edit=False, no_handle=False):
        self.answers = []  # (guest_query_id, text) per answerGuestQuery
        self.edits = []  # (inline_message_id, text) per accepted editMessageText
        self.edit_attempts = 0
        self.fail = fail
        self.fail_edit = fail_edit
        self.no_handle = no_handle

    async def answer_guest_query(self, guest_query_id, result):
        if self.fail:
            raise RuntimeError("query expired")
        self.answers.append((guest_query_id, result.input_message_content.message_text))
        return SimpleNamespace(inline_message_id=None if self.no_handle else "im-" + guest_query_id)

    async def edit_message_text(self, text, inline_message_id=None):
        self.edit_attempts += 1
        if self.fail_edit:
            raise RuntimeError("message can't be edited")
        self.edits.append((inline_message_id, text))


def guest_update(text, user_id=5, query_id="q1", caption=None):
    message = SimpleNamespace(
        text=text,
        caption=caption,
        guest_query_id=query_id,
        chat=SimpleNamespace(type="supergroup", id=-100123),
        from_user=SimpleNamespace(id=user_id),
        guest_bot_caller_user=None,
    )
    return SimpleNamespace(guest_message=message)


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestGuestMode(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy_patch = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy_patch.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write(
                "## What are your opening hours?\nWe are open from 9am to 6pm, Monday to Friday.\n\n"
                "## How do I book?\nSend /book in this chat and pick a time.\n"
            )
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)
        self.app = bot_main.create_application(self.config, self.faq_bot)
        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    def _context(self, bot=None):
        return SimpleNamespace(application=self.app, bot=bot or GuestBot())

    async def test_question_is_posted_as_a_placeholder_then_edited_into_the_answer(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        self.assertEqual(len(ctx.bot.answers), 1)
        query_id, placeholder = ctx.bot.answers[0]
        self.assertEqual(query_id, "q1")
        self.assertIn(placeholder, bot_main.GUEST_PLACEHOLDERS)
        self.assertEqual(len(ctx.bot.edits), 1)
        inline_id, text = ctx.bot.edits[0]
        self.assertEqual(inline_id, "im-q1")
        self.assertIn("9am to 6pm", text)

    async def test_placeholder_can_be_switched_off(self):
        ctx = self._context()
        with mock.patch.dict(os.environ, {"GUEST_PLACEHOLDER": "off"}):
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        self.assertEqual(len(ctx.bot.answers), 1)
        self.assertIn("9am to 6pm", ctx.bot.answers[0][1])
        self.assertEqual(ctx.bot.edits, [])

    async def test_failed_edit_is_retried_once_then_logged_not_raised(self):
        ctx = self._context(GuestBot(fail_edit=True))
        with mock.patch.object(bot_main, "GUEST_EDIT_RETRY_DELAY", 0):
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        self.assertEqual(ctx.bot.edit_attempts, 2)
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertFalse(rows[-1].get("delivered", False))

    async def test_no_inline_message_id_means_no_llm_call(self):
        ctx = self._context(GuestBot(no_handle=True))
        with mock.patch.object(self.faq_bot, "answer_async", new=mock.AsyncMock()) as answer:
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        answer.assert_not_called()
        self.assertEqual(ctx.bot.edits, [])

    async def test_expired_query_skips_the_llm_call(self):
        ctx = self._context(GuestBot(fail=True))
        with mock.patch.object(self.faq_bot, "answer_async", new=mock.AsyncMock()) as answer:
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        answer.assert_not_called()

    async def test_edit_over_4096_chars_is_cut(self):
        ctx = self._context()
        self.assertTrue(await bot_main._edit_guest(ctx.bot, "im-q9", "x" * 5000))
        text = ctx.bot.edits[0][1]
        self.assertEqual(len(text), 4096)
        self.assertTrue(text.endswith("…"))

    async def test_guest_query_is_logged_without_the_question_text(self):
        ctx = self._context()
        with self.assertLogs("faq-bot", level="INFO") as captured:
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?", user_id=42), ctx)
        text = "\n".join(captured.output)
        self.assertIn("Guest query received (user 42", text)
        self.assertIn("Guest query answered (mode", text)
        self.assertNotIn("when are you open", text)

    async def test_mention_is_stripped_before_logging(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@FAQBot when are you open?"), ctx)
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(rows[-1]["question"], "when are you open?")
        self.assertEqual(rows[-1]["status"], "answered")

    async def test_unknown_question_still_gets_the_fallback(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@faqbot what is the airspeed of a swallow?"), ctx)
        self.assertEqual(ctx.bot.edits, [("im-q1", self.config.unknown_reply)])

    async def test_empty_question_gets_a_hint(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@faqbot"), ctx)
        self.assertEqual(ctx.bot.answers, [("q1", bot_main.GUEST_HINT)])

    async def test_caption_is_used_when_there_is_no_text(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update(None, caption="@faqbot when are you open?"), ctx)
        self.assertIn("9am to 6pm", ctx.bot.edits[0][1])

    async def test_over_long_question_is_refused(self):
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@faqbot " + "a" * 2001), ctx)
        self.assertIn("under 2000", ctx.bot.answers[0][1])

    async def test_cooldown_and_daily_cap_apply_and_still_answer(self):
        self.app.bot_data["rate_limiter"] = RateLimiter(60.0)
        ctx = self._context()
        # Fixed clock: the limiter compares against time.monotonic(), which can
        # be small on a freshly started machine and would limit the first call.
        with mock.patch("src.commands.time.monotonic", return_value=1000.0):
            await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
            await bot_main.on_guest_message(guest_update("@faqbot how do I book?", query_id="q2"), ctx)
        self.assertIn("9am to 6pm", ctx.bot.edits[0][1])
        self.assertEqual(ctx.bot.answers[1][0], "q2")
        self.assertIn("One moment", ctx.bot.answers[1][1])

        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        self.app.bot_data["daily_cap"] = DailyCap(limit=1)
        ctx = self._context()
        await bot_main.on_guest_message(guest_update("@faqbot when are you open?", user_id=8), ctx)
        await bot_main.on_guest_message(guest_update("@faqbot how do I book?", user_id=8, query_id="q3"), ctx)
        self.assertIn("today's limit of 1", ctx.bot.answers[1][1])

    async def test_failed_delivery_is_logged_not_raised(self):
        ctx = self._context(GuestBot(fail=True))
        await bot_main.on_guest_message(guest_update("@faqbot when are you open?"), ctx)
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(rows[-1]["status"], "failed")

    async def test_answer_over_4096_chars_is_cut(self):
        ctx = self._context()
        await bot_main._answer_guest(ctx.bot, "q9", "x" * 5000)
        text = ctx.bot.answers[0][1]
        self.assertEqual(len(text), 4096)
        self.assertTrue(text.endswith("…"))

    async def test_update_without_a_guest_message_is_ignored(self):
        ctx = self._context()
        await bot_main.on_guest_message(SimpleNamespace(guest_message=None), ctx)
        self.assertEqual(ctx.bot.answers, [])


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestGuestWiring(unittest.TestCase):
    """Real telegram objects: the update parses, routes to the guest handler first, and is requested."""

    def test_guest_update_routes_to_the_guest_handler_first(self):
        data = {
            "update_id": 1,
            "guest_message": {
                "message_id": 1,
                "date": 0,
                "chat": {"id": -100123, "type": "supergroup", "title": "Friends"},
                "from": {"id": 5, "is_bot": False, "first_name": "A"},
                "text": "@faqbot when are you open?",
                "guest_query_id": "q1",
            },
        }
        update = telegram.Update.de_json(data, None)
        self.assertEqual(update.guest_message.guest_query_id, "q1")
        with mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"}):
            app = bot_main.create_application(
                load_config({"BOT_TOKEN": "tok", "DOCS_DIR": "."}), faq_bot=mock.Mock()
            )
        matching = [h for h in app.handlers[0] if h.check_update(update)]
        self.assertTrue(matching)
        self.assertIs(matching[0].callback, bot_main.on_guest_message)

    def test_polling_requests_guest_messages_but_not_unused_updates(self):
        self.assertIn("guest_message", bot_main.ALLOWED_UPDATES)
        self.assertIn("message", bot_main.ALLOWED_UPDATES)
        self.assertIn("inline_query", bot_main.ALLOWED_UPDATES)
        self.assertIn("callback_query", bot_main.ALLOWED_UPDATES)
        self.assertNotIn("chat_member", bot_main.ALLOWED_UPDATES)
        self.assertNotIn("message_reaction", bot_main.ALLOWED_UPDATES)


if __name__ == "__main__":
    unittest.main()
