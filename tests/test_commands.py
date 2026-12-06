import unittest
from unittest import mock
from datetime import datetime, timezone

from src.commands import (
    DailyCap,
    RateLimiter,
    format_stats,
    is_addressed_to_bot,
    is_admin,
    strip_mention,
)


class TestCommands(unittest.TestCase):
    def test_admin_closed_by_default(self):
        self.assertFalse(is_admin(set(), 123))
        self.assertFalse(is_admin(set(), None))
        self.assertTrue(is_admin({123}, 123))
        self.assertFalse(is_admin({123}, 456))

    def test_dm_always_addressed(self):
        self.assertTrue(is_addressed_to_bot(
            chat_type="private", text="hello", bot_username="faqbot", is_reply_to_bot=False))

    def test_group_needs_mention_or_reply(self):
        self.assertFalse(is_addressed_to_bot(
            chat_type="group", text="hello", bot_username="faqbot", is_reply_to_bot=False))
        self.assertTrue(is_addressed_to_bot(
            chat_type="group", text="@FaqBot hello", bot_username="faqbot", is_reply_to_bot=False))
        self.assertTrue(is_addressed_to_bot(
            chat_type="group", text="hello", bot_username="faqbot", is_reply_to_bot=True))
        # @faqbot2 is a different bot, not a mention of @faqbot.
        self.assertFalse(is_addressed_to_bot(
            chat_type="group", text="hey @faqbot2 hello", bot_username="faqbot", is_reply_to_bot=False))

    def test_strip_mention(self):
        self.assertEqual(strip_mention("@faqbot when open?", "faqbot"), "when open?")
        self.assertEqual(strip_mention("when open? @FAQBOT", "faqbot"), "when open?")
        self.assertEqual(strip_mention("hey @faqbot2 hello", "faqbot"), "hey @faqbot2 hello")
        self.assertEqual(strip_mention("hello", "faqbot"), "hello")

    def test_rate_limiter(self):
        limiter = RateLimiter(cooldown_seconds=5.0)
        self.assertFalse(limiter.is_limited(1))
        self.assertTrue(limiter.is_limited(1))
        self.assertFalse(limiter.is_limited(2))

    def test_rate_limiter_first_call_passes_on_a_freshly_booted_host(self):
        # time.monotonic() can be below the cooldown right after boot.
        with mock.patch("src.commands.time.monotonic", return_value=3.0):
            limiter = RateLimiter(cooldown_seconds=60.0)
            self.assertFalse(limiter.is_limited(1))
            self.assertTrue(limiter.is_limited(1))

    def test_daily_cap(self):
        cap = DailyCap(limit=2)
        today = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
        tomorrow = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        self.assertFalse(cap.check(1, today))
        self.assertFalse(cap.check(1, today))
        self.assertTrue(cap.check(1, today))
        self.assertFalse(cap.check(2, today))
        self.assertFalse(cap.check(1, tomorrow))

    def test_format_stats(self):
        out = format_stats({"total": 10, "answered": 7, "unanswered": 3, "failed": 0,
                            "top_unanswered": [{"question": "cats?", "count": 2}]})
        self.assertIn("10 total, 7 answered, 3 unanswered", out)
        self.assertIn("(2x) cats?", out)
        out = format_stats({"total": 5, "answered": 3, "unanswered": 1, "failed": 1,
                            "top_unanswered": []})
        self.assertIn("1 failed", out)
        self.assertIn("No unanswered questions yet", out)

    def test_format_stats_truncates_long_questions(self):
        out = format_stats({"total": 1, "answered": 0, "unanswered": 1, "failed": 0,
                            "top_unanswered": [{"question": "x" * 5000, "count": 1}]})
        self.assertLessEqual(len(out), 4096)
        self.assertIn("…", out)


if __name__ == "__main__":
    unittest.main()
