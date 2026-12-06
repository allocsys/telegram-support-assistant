"""Handler tests (wiring). Skipped when python-telegram-bot isn't installed,
so the stdlib-only CI job skips this file and the full-install job runs it."""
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
    from src.config import load_config
    from src.rag import FAQBot


class FakeMessage:
    def __init__(self, text, chat_type="private", user_id=1, chat_id=None, reply_to=None):
        self.text = text
        # Real Telegram: in a DM the chat id is the user id; in a group it
        # is the group id.
        self.chat = SimpleNamespace(type=chat_type, id=user_id if chat_id is None else chat_id)
        self.from_user = SimpleNamespace(id=user_id)
        self.reply_to_message = reply_to
        self.sent = []
        self.markups = []

    async def reply_text(self, text, reply_markup=None):
        self.sent.append(text)
        self.markups.append(reply_markup)
        return SimpleNamespace(message_id=len(self.sent))


class FakeBot:
    username = "faqbot"
    id = 999


class FakeUpdate:
    def __init__(self, message):
        self.message = message
        self.effective_message = message
        self.effective_user = message.from_user if message else None


class FakeContext:
    def __init__(self, app):
        self.application = app
        self.bot = FakeBot()


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestHandlers(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # This sandbox's no_proxy contains bracketed IPv6 literals
        # ("[::1]") that httpx can't parse when python-telegram-bot builds
        # its client. Neutralise it for the Application build only.
        self._proxy_patch = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy_patch.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write(
                "## What are your opening hours?\n"
                "We are open from 9am to 6pm, Monday to Friday.\n\n"
                "## How do I book?\n"
                "Send /book in this chat and pick a time.\n"
            )
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "ADMIN_IDS": "123",
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)
        self.app = bot_main.create_application(self.config, self.faq_bot)

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    def _context(self):
        return FakeContext(self.app)

    async def test_start_sends_greeting(self):
        msg = FakeMessage("/start")
        await bot_main.start(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertIn("Ask me anything", msg.sent[0])
        self.assertIn("I can answer things like:", msg.sent[0])
        self.assertIn("What are your opening hours?", msg.sent[0])

    async def test_user_over_daily_cap(self):
        from src.commands import DailyCap, RateLimiter

        self.app.bot_data["daily_cap"] = DailyCap(limit=1)
        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        ctx = self._context()
        msg1 = FakeMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg1), ctx)
        self.assertIn("9am to 6pm", msg1.sent[0])
        msg2 = FakeMessage("how do I book?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg2), ctx)
        self.assertEqual(
            msg2.sent, ["You have reached today's limit of 1 questions — please try again tomorrow."]
        )

    async def test_dm_question_answered_from_docs(self):
        msg = FakeMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertIn("9am to 6pm", msg.sent[0])
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "answered")

    async def test_group_mention_is_stripped_before_retrieval(self):
        # The @mention must not dilute the score or end up in the log.
        msg = FakeMessage("@faqbot what time do you open?", chat_type="group", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertIn("9am to 6pm", msg.sent[0])
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(rows[0]["question"], "what time do you open?")

    async def test_rate_limited_second_question(self):
        ctx = self._context()
        msg1 = FakeMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg1), ctx)
        msg2 = FakeMessage("how do I book?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg2), ctx)
        self.assertEqual(msg2.sent, ["One moment — please wait a few seconds between questions."])

    async def test_reload_refuses_non_admin(self):
        msg = FakeMessage("/reload", user_id=7)
        await bot_main.reload(FakeUpdate(msg), self._context())
        self.assertEqual(msg.sent, ["Only admins can reload the documents."])

    async def test_reload_works_for_admin(self):
        msg = FakeMessage("/reload", user_id=123)
        await bot_main.reload(FakeUpdate(msg), self._context())
        self.assertIn("Documents reloaded", msg.sent[0])

    async def test_stats_for_admin(self):
        msg = FakeMessage("/stats", user_id=123)
        await bot_main.stats(FakeUpdate(msg), self._context())
        self.assertIn("Questions:", msg.sent[0])

    async def test_channel_post_does_not_crash(self):
        # update.effective_message is None for channel posts.
        update = FakeUpdate(None)
        update.effective_message = None
        update.effective_user = None
        await bot_main.handle_message(update, self._context())
        await bot_main.start(update, self._context())
        # No exception, nothing sent.

    async def test_follow_up_question_uses_previous_exchange(self):
        from src.commands import RateLimiter

        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        # LLM mode: the fake cascade returns the booking text, so the
        # combined retry's excerpts are judged to cover "is it free?".
        self.faq_bot.cascade_chat = lambda prompt: "Send /book in this chat and pick a time."
        ctx = self._context()
        msg1 = FakeMessage("How do I book?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg1), ctx)
        self.assertIn("Send /book", msg1.sent[0])
        msg2 = FakeMessage("is it free?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg2), ctx)
        self.assertIn("Send /book", msg2.sent[0])

    async def test_memory_is_scoped_to_the_chat(self):
        from src.commands import RateLimiter

        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        self.faq_bot.cascade_chat = lambda prompt: "Send /book in this chat and pick a time."
        ctx = self._context()
        dm1 = FakeMessage("How do I book?", user_id=7)
        await bot_main.handle_message(FakeUpdate(dm1), ctx)
        self.assertIn("Send /book", dm1.sent[0])
        group = FakeMessage("@faqbot is it free?", chat_type="group", chat_id=-100, user_id=7)
        await bot_main.handle_message(FakeUpdate(group), ctx)
        self.assertEqual(group.sent[0], self.config.unknown_reply, "no DM context in the group")
        dm2 = FakeMessage("is it free?", user_id=7)
        await bot_main.handle_message(FakeUpdate(dm2), ctx)
        self.assertIn("Send /book", dm2.sent[0], "DM context intact")

    async def test_reload_clears_memory(self):
        from src.commands import RateLimiter

        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        ctx = self._context()
        msg1 = FakeMessage("How do I book?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg1), ctx)
        self.assertEqual(len(self.app.bot_data["memory"]), 1)
        await bot_main.reload(FakeUpdate(FakeMessage("/reload", user_id=123)), ctx)
        self.assertEqual(len(self.app.bot_data["memory"]), 0)
        # The follow-up after the reload starts from zero again.
        msg2 = FakeMessage("is it free?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg2), ctx)
        self.assertEqual(msg2.sent[0], self.config.unknown_reply)

    async def test_inline_query_returns_matching_chunks(self):
        query = FakeInlineQuery("book")
        await bot_main.on_inline_query(FakeInlineUpdate(query), self._context())
        self.assertEqual(len(query.answered), 1)
        results, cache_time = query.answered[0]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "How do I book?")
        self.assertIn("Send /book", results[0].input_message_content.message_text)
        self.assertEqual(cache_time, 60)

    async def test_inline_empty_query_shows_headings_to_browse(self):
        query = FakeInlineQuery("  ")
        await bot_main.on_inline_query(FakeInlineUpdate(query), self._context())
        results, _ = query.answered[0]
        self.assertEqual([r.title for r in results], ["What are your opening hours?", "How do I book?"])
        # Title and body agree: each article is its own heading's chunk.
        self.assertIn("9am to 6pm", results[0].input_message_content.message_text)
        self.assertIn("Send /book", results[1].input_message_content.message_text)

    async def test_inline_no_match_answers_empty(self):
        query = FakeInlineQuery("quantum flux")
        await bot_main.on_inline_query(FakeInlineUpdate(query), self._context())
        results, _ = query.answered[0]
        self.assertEqual(results, [])

    async def test_inline_vector_mode_applies_the_keyword_floor(self):
        # With an OpenAI key and a vector index, retrieve() trusts the
        # vector ranking and returns nearest chunks with no threshold.
        # Inline answers have no LLM judge, so the floor must be applied
        # here — a nonsense query must still answer empty.
        self.faq_bot.config.openai_api_key = "fake-key"

        class FakeVector:
            def search(self, question, top_k):
                return self_bot.chunks

        self_bot = self.faq_bot
        self.faq_bot.vector = FakeVector()
        query = FakeInlineQuery("quantum flux")
        await bot_main.on_inline_query(FakeInlineUpdate(query), self._context())
        results, _ = query.answered[0]
        self.assertEqual(results, [])

    async def test_inline_error_falls_back_to_empty_without_raising(self):
        query = FakeInlineQuery("book", fail=True)
        await bot_main.on_inline_query(FakeInlineUpdate(query), self._context())
        # Both answer attempts raised; the handler must not propagate.
        self.assertEqual(query.attempts, 2)

    async def test_inline_ignores_daily_cap_and_is_not_logged(self):
        from src.commands import DailyCap, RateLimiter

        self.app.bot_data["daily_cap"] = DailyCap(limit=1)
        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        ctx = self._context()
        msg = FakeMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), ctx)
        self.assertIn("9am to 6pm", msg.sent[0])
        # The cap is exhausted for typed questions, but inline still works.
        query = FakeInlineQuery("book", user_id=7)
        await bot_main.on_inline_query(FakeInlineUpdate(query), ctx)
        results, _ = query.answered[0]
        self.assertEqual(len(results), 1)
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(len(rows), 1, "the inline query was not logged")

    async def test_inline_second_query_within_two_seconds_is_throttled(self):
        query1 = FakeInlineQuery("book", user_id=42)
        await bot_main.on_inline_query(FakeInlineUpdate(query1), self._context())
        self.assertEqual(len(query1.answered[0][0]), 1)
        query2 = FakeInlineQuery("booking", user_id=42)
        await bot_main.on_inline_query(FakeInlineUpdate(query2), self._context())
        self.assertEqual(query2.answered[0][0], [])

    async def test_typing_signal_and_queued_note_while_answering(self):
        class FakeNote:
            deleted = False

            async def delete(self):
                FakeNote.deleted = True

        class SignalMessage(FakeMessage):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.actions = []
                self.chat.send_action = self._send_action

            async def _send_action(self, action):
                self.actions.append(action)

            async def reply_text(self, text, reply_markup=None):
                await super().reply_text(text, reply_markup)
                return FakeNote() if text == "Got it — answering shortly." else SimpleNamespace(message_id=1)

        self.faq_bot.cascade_chat = lambda prompt: "We are open 9am to 6pm."
        for _ in range(self.faq_bot.limiter.max_concurrent):
            self.faq_bot.limiter.acquire()  # saturate, so the question would queue
        self.faq_bot.limiter.queue_wait_s = 0
        msg = SignalMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertIn("typing", msg.actions)
        self.assertEqual(msg.sent[0], "Got it — answering shortly.")
        self.assertTrue(FakeNote.deleted)  # the note is removed afterwards
        self.assertIn("9am to 6pm", msg.sent[-1])  # saturated + no queue wait -> verbatim chunk

    async def test_no_queued_note_when_a_slot_is_free(self):
        self.faq_bot.cascade_chat = lambda prompt: "We are open 9am to 6pm."
        msg = FakeMessage("when are you open?", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertNotIn("Got it", msg.sent[0])

    async def test_application_processes_updates_concurrently(self):
        self.assertEqual(self.app.concurrent_updates, self.config.concurrent_updates)
        self.assertGreater(self.app.concurrent_updates, 1)

    async def test_default_mode_answers_unaddressed_group_question(self):
        self.assertEqual(self.config.group_mode, "questions")
        msg = FakeMessage("when are you open?", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertIn("9am to 6pm", msg.sent[0])

    async def test_default_mode_ignores_unaddressed_group_chatter(self):
        msg = FakeMessage("see you at nine", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(msg.sent, [])

    async def test_mention_mode_ignores_unaddressed_group_question(self):
        self.config.group_mode = "mention"
        msg = FakeMessage("when are you open?", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(msg.sent, [])

    async def _groupmode(self, user_id, *args):
        ctx = self._context()
        ctx.args = list(args)
        msg = FakeMessage("/groupmode", user_id=user_id)
        await bot_main.groupmode_command(FakeUpdate(msg), ctx)
        return msg.sent[0]

    async def test_groupmode_refuses_non_admin(self):
        self.assertEqual(await self._groupmode(7, "all"), "Only admins can change the group mode.")
        self.assertEqual(self.config.group_mode, "questions")

    async def test_groupmode_shows_current_mode(self):
        text = await self._groupmode(123)
        self.assertIn("Group mode: questions", text)
        self.assertIn("/groupmode mention | questions | all", text)

    async def test_groupmode_changes_mode_live_and_warns_without_storage(self):
        text = await self._groupmode(123, "ALL")
        self.assertIn("Group mode is now all", text)
        self.assertIn("until the next restart", text)
        self.assertEqual(self.config.group_mode, "all")

    async def test_groupmode_rejects_unknown_mode(self):
        text = await self._groupmode(123, "everything")
        self.assertIn("Unknown mode", text)
        self.assertEqual(self.config.group_mode, "questions")

    async def test_groupmode_saves_and_reset_restores_the_configured_mode(self):
        saved = []
        self.app.bot_data["persistence"] = SimpleNamespace(save_settings=saved.append)
        self.app.bot_data["default_group_mode"] = "mention"
        text = await self._groupmode(123, "all")
        self.assertNotIn("⚠️", text)
        text = await self._groupmode(123, "reset")
        self.assertIn("Group mode is now mention", text)
        self.assertEqual(saved, [{"group_mode": "all"}, {"group_mode": None}])
        self.assertEqual(self.config.group_mode, "mention")

    async def test_groupmode_keeps_the_change_but_warns_when_storage_fails(self):
        def broken(_updates):
            raise RuntimeError("store down")

        self.app.bot_data["persistence"] = SimpleNamespace(save_settings=broken)
        text = await self._groupmode(123, "mention")
        self.assertIn("could not save it", text)
        self.assertEqual(self.config.group_mode, "mention")

    async def test_questions_mode_answers_unaddressed_group_question(self):
        self.config.group_mode = "questions"
        msg = FakeMessage("when are you open?", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(len(msg.sent), 1)
        self.assertIn("9am to 6pm", msg.sent[0])

    async def test_open_group_message_without_answer_stays_silent_but_is_logged(self):
        self.config.group_mode = "all"
        msg = FakeMessage("did you watch the match yesterday", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(msg.sent, [])
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(rows[0]["status"], "unanswered")

    async def test_mention_in_all_mode_still_gets_the_fallback(self):
        self.config.group_mode = "all"
        msg = FakeMessage("@faqbot did you watch the match yesterday", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(msg), self._context())
        self.assertEqual(msg.sent, [self.config.unknown_reply])

    async def test_rate_limit_is_silent_for_open_group_messages(self):
        self.config.group_mode = "all"
        ctx = self._context()
        await bot_main.handle_message(FakeUpdate(FakeMessage("when are you open?", chat_type="supergroup", user_id=7)), ctx)
        open_msg = FakeMessage("and on sunday?", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(open_msg), ctx)
        self.assertEqual(open_msg.sent, [])
        mention = FakeMessage("@faqbot and on sunday?", chat_type="supergroup", user_id=7)
        await bot_main.handle_message(FakeUpdate(mention), ctx)
        self.assertEqual(mention.sent, ["One moment — please wait a few seconds between questions."])


class FakeInlineQuery:
    def __init__(self, query, user_id=1, fail=False):
        self.query = query
        self.from_user = SimpleNamespace(id=user_id)
        self.answered = []
        self.attempts = 0
        self.fail = fail

    async def answer(self, results, cache_time=None):
        self.attempts += 1
        if self.fail:
            raise RuntimeError("gone")
        self.answered.append((results, cache_time))


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestChunkTitle(unittest.TestCase):
    def test_caps_long_headings_and_falls_back_to_first_line(self):
        from src.corpus import Chunk

        long_heading = "## " + "Q" * 300 + "\nbody text"
        self.assertEqual(len(bot_main._chunk_title(Chunk(text=long_heading, source="faq.md"))), 256)
        no_heading = "plain first line\nsecond line"
        self.assertEqual(bot_main._chunk_title(Chunk(text=no_heading, source="faq.md")), "plain first line")


class FakeInlineUpdate:
    def __init__(self, inline_query):
        self.inline_query = inline_query
        self.effective_user = None


if __name__ == "__main__":
    unittest.main()
