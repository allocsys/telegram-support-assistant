"""Order lookup through the message handler. Skipped without python-telegram-bot."""
import json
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
    from src.orders import OrderLookupError
    from src.rag import FAQBot
    from tests.test_handoff_flow import Ctx, StaffBot, Upd, customer_message


class BrokenAdapter:
    def __init__(self, exc):
        self.exc = exc

    def lookup(self, order_id):
        raise self.exc


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestOrderFlow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write("## What are your opening hours?\nWe are open from 9am to 6pm, Monday to Friday.\n")
        orders = os.path.join(self.dir, "orders.json")
        with open(orders, "w", encoding="utf-8") as f:
            json.dump({"ORD-1001": {"status": "Shipped", "eta": "2026-12-09", "customer_name": "Ann"}}, f)
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "STAFF_CHAT_ID": "-100555",
            "ORDER_SOURCE": orders,
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
            "ESCALATION_LOG": os.path.join(self.dir, "escalations.log"),
        })
        self.app = bot_main.create_application(self.config, FAQBot(self.config))
        self.app.bot_data["rate_limiter"] = RateLimiter(0.0)
        self.app.bot_data["order_limiter"] = RateLimiter(0.0)
        self.bot = StaffBot()
        self.ctx = Ctx(self.app, self.bot)

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy.stop()

    async def ask(self, text, user_id=7):
        msg = customer_message(text, user_id=user_id)
        await bot_main.handle_message(Upd(msg), self.ctx)
        return msg

    async def test_known_order_gets_its_status_and_no_personal_data(self):
        msg = await self.ask("where is order ORD-1001?")
        self.assertEqual(msg.sent, ["Order ORD-1001: Shipped\nExpected: 2026-12-09"])
        self.assertNotIn("Ann", msg.sent[0])
        self.assertIsNone(msg.markups[0])

    async def test_question_log_hides_the_number(self):
        await self.ask("where is order ORD-1001?")
        rows = read_jsonl(_monthly_path(self.config.questions_log))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["status"], rows[0]["question"], rows[0]["source"]), ("answered", "where is order <order>?", "orders"))

    async def test_unknown_order_says_so_and_offers_a_person(self):
        msg = await self.ask("status of order ORD-9999")
        self.assertIn("could not find order ORD-9999", msg.sent[0])
        self.assertEqual(msg.markups[0].inline_keyboard[0][0].callback_data, "ho:ask")
        unanswered = read_jsonl(_monthly_path(self.config.unanswered_log))
        self.assertEqual(unanswered[0]["question"], "status of order <order>")

    async def test_source_down_gives_a_polite_message(self):
        for exc in (OrderLookupError("timeout"), RuntimeError("bug")):
            self.app.bot_data["orders"] = BrokenAdapter(exc)
            msg = await self.ask("order ORD-1001")
            self.assertEqual(msg.sent, [bot_main.ORDER_DOWN_TEXT])
            self.assertIsNotNone(msg.markups[0])

    async def test_groups_are_sent_to_a_private_chat(self):
        from tests.test_main import FakeMessage

        msg = FakeMessage("@supportbot where is order ORD-1001?", chat_type="supergroup", user_id=7, chat_id=-9)
        msg.from_user = SimpleNamespace(id=7, first_name="Ann", last_name=None, username="ann")
        await bot_main.handle_message(Upd(msg), self.ctx)
        self.assertEqual(msg.sent, [bot_main.ORDER_PRIVATE_TEXT])

    async def test_per_person_limits(self):
        self.app.bot_data["order_limiter"] = RateLimiter(60.0)
        first = await self.ask("order ORD-1001")
        self.assertIn("Shipped", first.sent[0])
        second = await self.ask("order ORD-1001")
        self.assertEqual(second.sent, [bot_main.ORDER_TOO_FAST_TEXT])
        self.assertIn("Shipped", (await self.ask("order ORD-1001", user_id=8)).sent[0])  # someone else is not limited
        self.app.bot_data["order_limiter"] = RateLimiter(0.0)
        self.app.bot_data["order_cap"] = DailyCap(1)
        await self.ask("order ORD-1001", user_id=9)
        capped = await self.ask("order ORD-1001", user_id=9)
        self.assertIn("today's limit of 1 order checks", capped.sent[0])

    async def test_ordinary_questions_still_use_the_documents(self):
        msg = await self.ask("when are you open?")
        self.assertIn("9am to 6pm", msg.sent[0])

    async def test_orders_off_leaves_order_questions_to_the_documents(self):
        config = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.dir})
        app = bot_main.create_application(config, FAQBot(config))
        self.assertIsNone(app.bot_data["orders"])
        app.bot_data["rate_limiter"] = RateLimiter(0.0)
        msg = customer_message("where is order ORD-1001?")
        await bot_main.handle_message(Upd(msg), Ctx(app, self.bot))
        self.assertNotIn("Shipped", " ".join(msg.sent))

    async def test_order_exchange_goes_into_the_handoff_transcript_without_the_number(self):
        await self.ask("where is order ORD-1001?")
        turns = self.app.bot_data["handoff"].transcript(7)
        self.assertEqual(turns[0], ("user", "where is order <order>?"))
        self.assertIn("Shipped", turns[1][1])


if __name__ == "__main__":
    unittest.main()
