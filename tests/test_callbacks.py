"""Inline-button tap handling (menu screens and answers are edited in place).
Skipped when python-telegram-bot isn't installed."""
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
    from src.buttons import answer_buttons
    from src.config import load_config
    from src.memory import conversation_key
    from src.rag import FAQBot
    from tests.test_main import FakeContext, FakeMessage


class FakeQuery:
    def __init__(self, data, message):
        self.data = data
        self.message = message
        self.acks = []  # (text, show_alert)
        self.edits = []  # (text, markup) from edit_message_text
        self.markup_edits = []  # markups from edit_message_reply_markup
        self.fail_edit = None  # an exception to raise from edit_message_text

    async def answer(self, text=None, show_alert=False):
        self.acks.append((text, show_alert))

    async def edit_message_text(self, text, reply_markup=None):
        if self.fail_edit is not None:
            raise self.fail_edit
        self.edits.append((text, reply_markup))
        self.message.text = text
        self.message.reply_markup = reply_markup

    async def edit_message_reply_markup(self, reply_markup=None):
        self.markup_edits.append(reply_markup)
        self.message.reply_markup = reply_markup


class FakeCallbackUpdate:
    def __init__(self, data, user_id=1, text="We are open 9am to 6pm.", reply_markup=None):
        self.message = FakeMessage(text, user_id=user_id)
        self.message.reply_markup = reply_markup
        self.callback_query = FakeQuery(data, self.message)
        self.effective_message = self.message
        self.effective_user = SimpleNamespace(id=user_id)


def keyboard_data(markup):
    if markup is None:
        return []
    return [b.callback_data for row in markup.inline_keyboard for b in row]


def fake_answer(text, mode="llm"):
    async def answer_async(question, previous=None):
        return SimpleNamespace(text=text, mode=mode, source=None)

    return answer_async


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestCallbacks(unittest.IsolatedAsyncioTestCase):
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
            "ADMIN_IDS": "123",
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)
        self.app = bot_main.create_application(self.config, self.faq_bot)
        self.app.bot_data["rate_limiter"].cooldown = 0

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    async def tap(self, data, fail_edit=None, **kw):
        upd = FakeCallbackUpdate(data, **kw)
        upd.callback_query.fail_edit = fail_edit
        await bot_main.on_callback(upd, FakeContext(self.app))
        return upd

    def add_questions(self, count):
        """Add `count` more sections so the list needs more than one page."""
        with open(os.path.join(self.dir, "more.md"), "w", encoding="utf-8") as f:
            for i in range(count):
                f.write(f"## Extra question {i}\nAnswer number {i}.\n\n")
        self.faq_bot.reload()

    # -- questions -------------------------------------------------------
    async def test_question_tap_edits_the_menu_into_the_answer(self):
        upd = await self.tap("q:0")
        query = upd.callback_query
        self.assertEqual(query.acks, [(None, False)])
        self.assertEqual(upd.message.sent, [])  # nothing new: the menu message was edited
        self.assertIn("Looking it up", query.edits[0][0])
        self.assertIn("9am to 6pm", query.edits[-1][0])
        self.assertEqual(keyboard_data(query.edits[-1][1]), ["fb:up", "fb:down", "menu:qp:0", "menu:home"])

    async def test_cached_question_skips_the_looking_up_note(self):
        await self.tap("q:0")
        upd = await self.tap("q:0")
        self.assertEqual(len(upd.callback_query.edits), 1)
        self.assertIn("9am to 6pm", upd.callback_query.edits[0][0])

    async def test_question_on_second_page_goes_back_to_that_page(self):
        self.add_questions(7)  # 9 questions in total, so 2 pages
        upd = await self.tap("q:7")
        self.assertIn("menu:qp:1", keyboard_data(upd.callback_query.edits[-1][1]))

    async def test_fallback_answer_has_no_vote_row_and_is_not_remembered(self):
        with mock.patch.object(self.faq_bot, "answer_async", fake_answer("I don't know.", mode="fallback")):
            upd = await self.tap("q:0")
        self.assertEqual(keyboard_data(upd.callback_query.edits[-1][1]), ["menu:qp:0", "menu:home"])
        key = conversation_key(upd.message.chat.id, 1, None)
        self.assertIsNone(self.app.bot_data["memory"].recall(key))

    async def test_long_answer_follows_as_new_messages(self):
        with mock.patch.object(self.faq_bot, "answer_async", fake_answer("word " * 1500)):
            upd = await self.tap("q:0")
        last = upd.callback_query.edits[-1]
        self.assertEqual(last[0], bot_main.LONG_ANSWER_TEXT)
        self.assertEqual(keyboard_data(last[1]), ["menu:qp:0"])
        self.assertTrue(upd.message.sent)

    async def test_failed_edit_falls_back_to_a_new_message(self):
        upd = await self.tap("q:0", fail_edit=Exception("message can't be edited"))
        self.assertIn("9am to 6pm", upd.message.sent[0])
        self.assertEqual(keyboard_data(upd.message.markups[0]), ["fb:up", "fb:down"])

    async def test_message_not_modified_is_not_an_error(self):
        upd = await self.tap("q:0", fail_edit=Exception("Bad Request: message is not modified"))
        self.assertEqual(upd.message.sent, [])

    async def test_stale_index_shows_a_popup(self):
        upd = await self.tap("q:9")
        self.assertEqual(upd.callback_query.edits, [])
        text, alert = upd.callback_query.acks[0]
        self.assertIn("out of date", text)
        self.assertTrue(alert)

    async def test_rapid_taps_get_a_popup_and_leave_the_menu_alone(self):
        self.app.bot_data["rate_limiter"].cooldown = 60
        await self.tap("q:0")
        second = await self.tap("q:1")
        self.assertEqual(second.callback_query.edits, [])
        self.assertEqual(second.message.sent, [])
        text, alert = second.callback_query.acks[0]
        self.assertIn("One moment", text)
        self.assertTrue(alert)

    async def test_unknown_data_ignored(self):
        upd = await self.tap("drop table")
        self.assertEqual(upd.message.sent, [])
        self.assertEqual(upd.callback_query.edits, [])
        self.assertEqual(len(upd.callback_query.acks), 1)

    # -- feedback --------------------------------------------------------
    async def test_feedback_logged_without_user_id_and_only_the_vote_row_removed(self):
        markup = bot_main._markup(answer_buttons(0))
        upd = await self.tap("fb:up", user_id=424242, reply_markup=markup)
        self.assertEqual(len(upd.callback_query.markup_edits), 1)
        self.assertEqual(keyboard_data(upd.callback_query.markup_edits[0]), ["menu:qp:0", "menu:home"])
        rows = read_jsonl(_monthly_path(self.config.feedback_log))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["vote"], "up")
        self.assertNotIn("424242", str(rows[0]))

    async def test_feedback_on_a_bare_vote_keyboard_removes_all_buttons(self):
        from src.buttons import feedback_buttons

        upd = await self.tap("fb:down", reply_markup=bot_main._markup(feedback_buttons()))
        self.assertIsNone(upd.callback_query.markup_edits[0])

    # -- menu screens ----------------------------------------------------
    async def test_menu_questions_edits_in_place_and_home_goes_back(self):
        upd = await self.tap("menu:questions")
        self.assertEqual(upd.message.sent, [])
        text, markup = upd.callback_query.edits[0]
        self.assertEqual(text, "Tap a question:")
        self.assertEqual(keyboard_data(markup)[0], "q:0")
        self.assertIn("menu:home", keyboard_data(markup))
        home = await self.tap("menu:home")
        self.assertIn("I can answer things like", home.callback_query.edits[0][0])

    async def test_question_list_pages(self):
        self.add_questions(7)  # 9 questions: pages of 6 and 3
        first = await self.tap("menu:qp:0")
        data = keyboard_data(first.callback_query.edits[0][1])
        self.assertIn("q:5", data)
        self.assertNotIn("q:6", data)
        self.assertIn("menu:qp:1", data)
        second = await self.tap("menu:qp:1")
        data = keyboard_data(second.callback_query.edits[0][1])
        self.assertIn("q:6", data)
        self.assertIn("q:8", data)
        self.assertIn("menu:qp:0", data)
        self.assertNotIn("menu:qp:2", data)

    async def test_page_number_past_the_end_is_clamped(self):
        upd = await self.tap("menu:qp:99")
        self.assertEqual(keyboard_data(upd.callback_query.edits[0][1])[0], "q:0")

    async def test_help_screen_and_noop(self):
        helped = await self.tap("menu:help")
        self.assertIn("Just type your question", helped.callback_query.edits[0][0])
        noop = await self.tap("menu:noop")
        self.assertEqual(noop.callback_query.edits, [])
        self.assertEqual(len(noop.callback_query.acks), 1)

    async def test_failed_screen_edit_falls_back_to_a_new_message(self):
        upd = await self.tap("menu:help", fail_edit=Exception("message to edit not found"))
        self.assertIn("Just type your question", upd.message.sent[0])

    async def test_screens_are_cached_and_cleared_when_documents_change(self):
        screens = self.app.bot_data["screens"]
        await self.tap("menu:questions")
        await self.tap("menu:questions")
        self.assertEqual(screens.hits, 1)
        await self.tap("admin:reload", user_id=123)
        self.assertEqual(len(screens._data), 0)

    # -- admin -----------------------------------------------------------
    async def test_admin_screens_refuse_non_admins_with_a_popup(self):
        for data in ("menu:admin", "admin:reload", "admin:stats", "admin:docs", "admin:upload"):
            upd = await self.tap(data, user_id=1)
            self.assertEqual(upd.callback_query.edits, [], data)
            self.assertEqual(upd.message.sent, [], data)
            self.assertEqual(upd.callback_query.acks[0], ("Admins only.", True), data)

    async def test_admin_submenu_for_admins(self):
        upd = await self.tap("menu:admin", user_id=123)
        data = keyboard_data(upd.callback_query.edits[0][1])
        self.assertIn("admin:reload", data)
        self.assertIn("admin:upload", data)

    async def test_admin_reload_and_stats_edit_in_place_with_back_to_admin(self):
        reloaded = await self.tap("admin:reload", user_id=123)
        text, markup = reloaded.callback_query.edits[0]
        self.assertIn("Documents reloaded", text)
        self.assertEqual(keyboard_data(markup), ["menu:admin"])
        stats = await self.tap("admin:stats", user_id=123)
        self.assertIn("Questions:", stats.callback_query.edits[0][0])
        self.assertEqual(stats.message.sent, [])

    async def test_admin_group_mode_picker_and_change(self):
        upd = await self.tap("admin:groupmode", user_id=123)
        text, markup = upd.callback_query.edits[0]
        self.assertIn("Group mode:", text)
        self.assertIn("admin:gm:all", keyboard_data(markup))
        upd = await self.tap("admin:gm:all", user_id=123)
        text, markup = upd.callback_query.edits[0]
        self.assertIn("Group mode is now all", text)
        self.assertEqual(self.config.group_mode, "all")
        self.assertTrue(keyboard_data(markup)[2] == "admin:gm:all")
        upd = await self.tap("admin:gm:reset", user_id=123)
        self.assertIn("Group mode is now", upd.callback_query.edits[0][0])

    async def test_group_mode_buttons_refuse_non_admins(self):
        for data in ("admin:groupmode", "admin:gm:all"):
            upd = await self.tap(data, user_id=1)
            self.assertEqual(upd.callback_query.edits, [], data)
            self.assertEqual(upd.callback_query.acks[0], ("Admins only.", True), data)

    async def test_admin_reload_failure_is_reported_and_keeps_the_index(self):
        with mock.patch.object(self.faq_bot, "reload", side_effect=ValueError("bad file")):
            upd = await self.tap("admin:reload", user_id=123)
        self.assertIn("Could not reload documents: bad file", upd.callback_query.edits[0][0])
        self.assertTrue(self.faq_bot.chunks)

    async def test_admin_docs_and_upload_screens(self):
        docs = await self.tap("admin:docs", user_id=123)
        self.assertIn("faq.md", docs.callback_query.edits[0][0])
        upload = await self.tap("admin:upload", user_id=123)
        self.assertIn("Send me a PDF", upload.callback_query.edits[0][0])

    # -- /start ----------------------------------------------------------
    async def test_start_shows_admin_button_only_for_admins(self):
        admin_msg = FakeMessage("/start", user_id=123)
        await bot_main.start(SimpleNamespace(message=admin_msg, effective_message=admin_msg, effective_user=admin_msg.from_user), FakeContext(self.app))
        self.assertIn("menu:admin", keyboard_data(admin_msg.markups[0]))
        user_msg = FakeMessage("/start", user_id=1)
        await bot_main.start(SimpleNamespace(message=user_msg, effective_message=user_msg, effective_user=user_msg.from_user), FakeContext(self.app))
        self.assertNotIn("menu:admin", keyboard_data(user_msg.markups[0]))


if __name__ == "__main__":
    unittest.main()
