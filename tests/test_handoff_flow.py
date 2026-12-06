"""Live-agent handoff wiring: /human, relay both ways, /done, /endchat, the
fallback button and the stats line. Skipped without python-telegram-bot."""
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
    from tests.test_main import FakeMessage, FakeUpdate

STAFF = -100555


class StaffBot:
    """Records what the bot sends; a forum staff chat hands out topic ids."""

    username = "supportbot"
    id = 999

    def __init__(self, forum=False, fail_send_to=None):
        self.forum = forum
        self.fail_send_to = fail_send_to
        self.sent = []  # (chat_id, text, thread_id, reply_to)
        self.topics = []
        self._next = 100

    async def get_chat(self, chat_id):
        return SimpleNamespace(id=chat_id, is_forum=self.forum)

    async def create_forum_topic(self, chat_id, name):
        self.topics.append(name)
        return SimpleNamespace(message_thread_id=555)

    async def send_message(self, chat_id, text, message_thread_id=None, reply_to_message_id=None):
        if chat_id == self.fail_send_to:
            raise RuntimeError("blocked")
        self._next += 1
        self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
        return SimpleNamespace(message_id=self._next)

    def to(self, chat_id):
        return [s for s in self.sent if s[0] == chat_id]


class Ctx:
    def __init__(self, app, bot):
        self.application = app
        self.bot = bot
        self.args = []


def staff_message(text, thread_id=None, reply_to=None, bot=False):
    msg = FakeMessage(text, chat_type="supergroup", user_id=77, chat_id=STAFF)
    msg.from_user = SimpleNamespace(id=77, is_bot=bot)
    msg.message_thread_id = thread_id
    msg.is_topic_message = thread_id is not None
    msg.reply_to_message = SimpleNamespace(message_id=reply_to) if reply_to else None
    return msg


def customer_message(text, user_id=7):
    msg = FakeMessage(text, user_id=user_id)
    msg.from_user = SimpleNamespace(id=user_id, first_name="Ann", last_name=None, username="ann")
    return msg


if TELEGRAM:

    class Upd(FakeUpdate):
        def __init__(self, message):
            super().__init__(message)
            self.effective_chat = message.chat


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestHandoffFlow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write("## What are your opening hours?\nWe are open from 9am to 6pm, Monday to Friday.\n")
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "ADMIN_IDS": "123",
            "STAFF_CHAT_ID": str(STAFF),
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
            "ESCALATION_LOG": os.path.join(self.dir, "escalations.log"),
        })
        self.app = bot_main.create_application(self.config, FAQBot(self.config))
        self.bot = StaffBot()
        self.ctx = Ctx(self.app, self.bot)

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy.stop()

    def escalations(self):
        return read_jsonl(_monthly_path(self.config.escalation_log))

    async def open_chat(self, text="/human"):
        msg = customer_message(text)
        await bot_main.human_command(Upd(msg), self.ctx)
        return msg

    async def test_human_opens_a_chat_and_posts_the_transcript(self):
        question = customer_message("when are you open?")
        await bot_main.handle_message(Upd(question), self.ctx)
        msg = await self.open_chat()
        self.assertEqual(msg.sent, [bot_main.HANDOFF_OPENED_TEXT])
        header = self.bot.to(STAFF)[0]
        self.assertIn("New chat: @ann", header[1])
        self.assertIn("Customer: when are you open?", header[1])
        self.assertIn("Bot: ", header[1])
        self.assertEqual([r["event"] for r in self.escalations()], ["opened"])
        user = self.escalations()[0]["user"]
        self.assertEqual(len(user), 10)  # a short hash, never the Telegram id
        self.assertNotIn("7", [user])

    async def test_human_twice_does_not_open_a_second_chat(self):
        await self.open_chat()
        msg = await self.open_chat()
        self.assertEqual(msg.sent, [bot_main.HANDOFF_ALREADY_TEXT])
        self.assertEqual(len(self.bot.to(STAFF)), 1)

    async def test_human_in_a_group_is_refused(self):
        msg = FakeMessage("/human", chat_type="supergroup", user_id=7, chat_id=-5)
        await bot_main.human_command(Upd(msg), self.ctx)
        self.assertEqual(msg.sent, [bot_main.HANDOFF_PRIVATE_TEXT])
        self.assertEqual(self.bot.sent, [])

    async def test_without_staff_chat_handoff_is_off(self):
        config = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.dir})
        app = bot_main.create_application(config, FAQBot(config))
        msg = customer_message("/human")
        await bot_main.human_command(Upd(msg), Ctx(app, self.bot))
        self.assertEqual(msg.sent, [bot_main.HANDOFF_OFF_TEXT])

    async def test_customer_message_is_relayed_and_the_bot_stays_out(self):
        await self.open_chat()
        msg = customer_message("where is my parcel?")
        await bot_main.handle_message(Upd(msg), self.ctx)
        self.assertEqual(msg.sent, [])  # no bot answer
        relayed = self.bot.to(STAFF)[-1]
        self.assertEqual(relayed[1], "@ann: where is my parcel?")
        self.assertEqual(relayed[3], 101)  # replies to the header (no topics)
        self.assertEqual(read_jsonl(_monthly_path(self.config.questions_log)), [])

    async def test_agent_reply_to_a_message_reaches_the_customer(self):
        await self.open_chat()
        await bot_main.handle_message(Upd(customer_message("hello?")), self.ctx)
        relayed_id = 102  # header is 101, the relayed message 102
        await bot_main.on_staff_message(Upd(staff_message("Hi Ann, checking now", reply_to=relayed_id)), self.ctx)
        self.assertEqual(self.bot.to(7), [(7, "Hi Ann, checking now", None, None)])

    async def test_agent_message_that_belongs_to_no_chat_is_ignored(self):
        await self.open_chat()
        await bot_main.on_staff_message(Upd(staff_message("talking among ourselves")), self.ctx)
        await bot_main.on_staff_message(Upd(staff_message("bot echo", reply_to=101, bot=True)), self.ctx)
        self.assertEqual(self.bot.to(7), [])

    async def test_forum_staff_chat_gets_a_topic_and_routes_by_topic(self):
        self.bot.forum = True
        await self.open_chat()
        self.assertEqual(self.bot.topics, ["@ann"])
        self.assertEqual(self.bot.to(STAFF)[0][2], 555)
        await bot_main.handle_message(Upd(customer_message("help")), self.ctx)
        self.assertEqual(self.bot.to(STAFF)[-1][2:], (555, None))
        await bot_main.on_staff_message(Upd(staff_message("On it", thread_id=555)), self.ctx)
        self.assertEqual(self.bot.to(7)[-1][1], "On it")

    async def test_done_closes_the_chat_and_the_bot_answers_again(self):
        await self.open_chat()
        done = staff_message("/done", reply_to=101)
        await bot_main.done_command(Upd(done), self.ctx)
        self.assertEqual(self.bot.to(7)[-1][1], bot_main.HANDOFF_ENDED_TEXT)
        self.assertIn("closed", done.sent[0])
        closed = self.escalations()[-1]
        self.assertEqual((closed["event"], closed["closed_by"]), ("closed", "agent"))
        msg = customer_message("when are you open?")
        await bot_main.handle_message(Upd(msg), self.ctx)
        self.assertIn("9am to 6pm", msg.sent[0])

    async def test_done_outside_a_chat_explains(self):
        done = staff_message("/done")
        await bot_main.done_command(Upd(done), self.ctx)
        self.assertIn("inside a customer's topic", done.sent[0])

    async def test_endchat_by_the_customer_tells_the_staff(self):
        await self.open_chat()
        msg = customer_message("/endchat")
        await bot_main.endchat_command(Upd(msg), self.ctx)
        self.assertEqual(msg.sent, [bot_main.HANDOFF_ENDED_TEXT])
        self.assertIn("ended the chat", self.bot.to(STAFF)[-1][1])
        self.assertEqual(self.escalations()[-1]["closed_by"], "customer")
        again = customer_message("/endchat")
        await bot_main.endchat_command(Upd(again), self.ctx)
        self.assertEqual(again.sent, [bot_main.HANDOFF_NONE_TEXT])

    async def test_staff_chat_unreachable_gives_a_polite_error_and_no_session(self):
        self.bot.fail_send_to = STAFF
        msg = await self.open_chat()
        self.assertEqual(msg.sent, [bot_main.HANDOFF_DOWN_TEXT])
        self.assertEqual(self.escalations(), [])
        self.bot.fail_send_to = None
        msg = await self.open_chat()
        self.assertEqual(msg.sent, [bot_main.HANDOFF_OPENED_TEXT])

    async def test_unanswered_question_offers_the_button_and_it_opens_a_chat(self):
        msg = customer_message("what is the airspeed of a swallow?")
        await bot_main.handle_message(Upd(msg), self.ctx)
        markup = msg.markups[-1]
        self.assertEqual(markup.inline_keyboard[0][0].callback_data, "ho:ask")
        # An answered question keeps the vote buttons, not the handoff button.
        ok = customer_message("when are you open?")
        await bot_main.handle_message(Upd(ok), self.ctx)
        self.assertNotIn("ho:ask", str(ok.markups[-1]))
        from tests.test_callbacks import FakeCallbackUpdate

        tap = FakeCallbackUpdate("ho:ask", user_id=7)
        tap.effective_user = SimpleNamespace(id=7, first_name="Ann", last_name=None, username="ann")
        await bot_main.on_callback(tap, self.ctx)
        self.assertEqual(tap.callback_query.acks, [(None, False)])
        self.assertEqual(tap.message.sent, [bot_main.HANDOFF_OPENED_TEXT])
        self.assertEqual(self.escalations()[0]["reason"], "unanswered")
        self.assertIn("the documents had no answer", self.bot.to(STAFF)[0][1])

    async def test_stats_include_the_live_chat_line(self):
        await self.open_chat()
        self.assertIn("Live-agent chats this month: 1 opened (1 requested)", bot_main._stats_text(self.config))
        off = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.dir})
        self.assertNotIn("Live-agent", bot_main._stats_text(off))


if __name__ == "__main__":
    unittest.main()
