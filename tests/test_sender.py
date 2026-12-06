from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from src.sender import LIMIT, send_reply, split_message


class FakeMessage:
    def __init__(self):
        self.sent = []
        self._n = 0

    async def reply_text(self, text):
        self._n += 1
        self.sent.append(text)
        msg = AsyncMock()
        msg.message_id = self._n
        return msg


class TestSender(unittest.IsolatedAsyncioTestCase):
    def test_short_text_single_chunk(self):
        self.assertEqual(split_message("hello"), ["hello"])
        self.assertEqual(len(split_message("x" * LIMIT)), 1)

    def test_over_limit_splits_within_limit(self):
        parts = split_message("a" * LIMIT + "b")
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(len(p) <= LIMIT for p in parts))
        self.assertEqual("".join(parts), "a" * LIMIT + "b")

    def test_splits_at_paragraph_breaks(self):
        para = "First paragraph. " * 200
        text = (para + "\n\nSecond paragraph. ") * 10
        parts = split_message(text)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= LIMIT for p in parts))
        joined = " ".join(parts)
        self.assertIn("First paragraph", joined)
        self.assertIn("Second paragraph", joined)

    async def test_send_reply_sends_chunks_in_order(self):
        msg = FakeMessage()
        ids = await send_reply(msg, "word " * 1000 + "end")
        self.assertGreater(len(msg.sent), 1)
        self.assertTrue(all(len(s) <= LIMIT for s in msg.sent))
        self.assertEqual(ids, list(range(1, len(msg.sent) + 1)))
        self.assertIn("end", " ".join(msg.sent))

    async def test_empty_text_raises_instead_of_sending(self):
        msg = FakeMessage()
        with self.assertRaisesRegex(ValueError, "Nothing to send"):
            await send_reply(msg, "")
        with self.assertRaisesRegex(ValueError, "Nothing to send"):
            await send_reply(msg, " " * 5000)
        self.assertEqual(split_message(""), [])
        self.assertEqual(split_message("   "), [])
        self.assertEqual(msg.sent, [])

    async def test_flood_error_retries_the_chunk_once(self):
        calls = {"n": 0}

        class FloodMessage(FakeMessage):
            async def reply_text(self, text):
                calls["n"] += 1
                if calls["n"] == 2:
                    err = Exception("flood")
                    err.retry_after = 0
                    raise err
                return await super().reply_text(text)

        msg = FloodMessage()
        ids = await send_reply(msg, "word " * 1000 + "end")
        self.assertGreater(len(msg.sent), 1)
        self.assertEqual(calls["n"], len(msg.sent) + 1)
        self.assertEqual(ids, list(range(1, len(msg.sent) + 1)))

    async def test_permanent_failure_reports_delivered_count(self):
        class FailingMessage(FakeMessage):
            async def reply_text(self, text):
                if text.startswith("chunk2"):
                    raise RuntimeError("blocked")
                return await super().reply_text(text)

        msg = FailingMessage()
        text = "a" * LIMIT + "\n\nchunk2 " + "b" * 100
        with self.assertRaises(RuntimeError) as ctx:
            await send_reply(msg, text)
        self.assertEqual(getattr(ctx.exception, "delivered", None), 1)


if __name__ == "__main__":
    unittest.main()


class TestSenderButtons(unittest.IsolatedAsyncioTestCase):
    async def test_buttons_only_on_last_chunk(self):
        calls = []

        class Msg:
            async def reply_text(self, text, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(message_id=len(calls))

        await send_reply(Msg(), "word " * 2000, reply_markup="MARKUP")
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[0], {})
        self.assertEqual(calls[-1], {"reply_markup": "MARKUP"})
