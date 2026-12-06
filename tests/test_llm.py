import json
import unittest
from datetime import datetime, timezone

from src.llm import (
    Cooldowns,
    daily_quota_cooldown_seconds,
    is_daily_quota_error,
    make_cascade_chat,
    parse_retry_delay_seconds,
)


def ok(text):
    return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]})


def err(status, message):
    return status, json.dumps({"error": {"message": message}})


class FakeHttp:
    """Answers by (model, key); records every call."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        model = url.split("/models/")[1].split(":")[0]
        key = headers["x-goog-api-key"]
        self.calls.append((model, key))
        return self.handler(model, key)


class TestCascade(unittest.TestCase):
    def chat(self, http, keys=("k0", "k1"), models=("m1", "m2"), **kw):
        return make_cascade_chat(
            gemini_keys=list(keys), gemini_models=list(models), http_post=http, **kw
        )

    def test_uses_first_model_and_key_when_healthy(self):
        http = FakeHttp(lambda m, k: ok("hi"))
        self.assertEqual(self.chat(http)("q"), "hi")
        self.assertEqual(http.calls, [("m1", "k0")])

    def test_rotates_starting_key(self):
        http = FakeHttp(lambda m, k: ok("hi"))
        chat = self.chat(http)
        chat("q")
        chat("q")
        self.assertEqual([k for _, k in http.calls], ["k0", "k1"])

    def test_429_tries_next_key_on_same_model_first(self):
        http = FakeHttp(lambda m, k: err(429, "Please retry in 30s") if k == "k0" else ok("from k1"))
        self.assertEqual(self.chat(http)("q"), "from k1")
        self.assertEqual(http.calls, [("m1", "k0"), ("m1", "k1")])

    def test_all_keys_limited_falls_to_next_model(self):
        http = FakeHttp(lambda m, k: err(429, "quota") if m == "m1" else ok("from m2"))
        self.assertEqual(self.chat(http)("q"), "from m2")
        self.assertEqual([m for m, _ in http.calls], ["m1", "m1", "m2"])

    def test_429_cooldown_skips_pair_until_it_expires(self):
        t = [1000.0]
        clock = lambda: t[0]  # noqa: E731
        http = FakeHttp(lambda m, k: err(429, "Please retry in 30s") if m == "m1" else ok("ok"))
        chat = self.chat(http, keys=("k0",), clock=clock)
        chat("q")
        chat("q")
        self.assertEqual([m for m, _ in http.calls], ["m1", "m2", "m2"])
        t[0] += 31
        chat("q")
        self.assertEqual(http.calls[3][0], "m1")

    def test_503_cools_model_and_skips_remaining_keys(self):
        http = FakeHttp(lambda m, k: err(503, "overloaded") if m == "m1" else ok("ok"))
        self.chat(http)("q")
        self.assertEqual(http.calls, [("m1", "k0"), ("m2", "k0")])

    def test_rejected_key_is_skipped_afterwards(self):
        http = FakeHttp(
            lambda m, k: err(400, "API key not valid. Please pass a valid API key.") if k == "bad" else ok("ok")
        )
        chat = self.chat(http, keys=("bad", "good"))
        chat("q")
        chat("q")
        self.assertEqual(sum(1 for _, k in http.calls if k == "bad"), 1)

    def test_404_moves_to_next_model(self):
        http = FakeHttp(lambda m, k: err(404, "not found") if m == "old" else ok("ok"))
        self.assertEqual(self.chat(http, models=("old", "new"))("q"), "ok")
        self.assertEqual([m for m, _ in http.calls], ["old", "new"])

    def test_openai_is_the_last_fallback(self):
        http = FakeHttp(lambda m, k: err(429, "quota"))
        chat = self.chat(http, keys=("k0",), models=("m1",), openai_chat=lambda p: "from openai")
        self.assertEqual(chat("q"), "from openai")

    def test_raises_when_everything_fails(self):
        http = FakeHttp(lambda m, k: err(503, "down"))
        with self.assertRaisesRegex(RuntimeError, "All LLM providers failed"):
            self.chat(http, keys=("k0",), models=("m1",))("q")


class TestHelpers(unittest.TestCase):
    def test_parse_retry_delay(self):
        self.assertEqual(parse_retry_delay_seconds("Please retry in 34.5s."), 35)
        self.assertEqual(parse_retry_delay_seconds('{"retryDelay": "12s"}'), 12)
        self.assertEqual(parse_retry_delay_seconds("no hint"), 60)
        self.assertEqual(parse_retry_delay_seconds("retry in 0.2s"), 5)

    def test_daily_quota_detection(self):
        self.assertTrue(is_daily_quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
        self.assertFalse(is_daily_quota_error("GenerateRequestsPerMinutePerProjectPerModel"))

    def test_daily_cooldown_within_a_day(self):
        s = daily_quota_cooldown_seconds(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc))
        self.assertTrue(60 <= s <= 86430)

    def test_cooldowns_expire(self):
        t = [0.0]
        cd = Cooldowns(lambda: t[0])
        cd.set("x", 10)
        self.assertTrue(cd.is_cooling("x"))
        t[0] = 11
        self.assertFalse(cd.is_cooling("x"))


if __name__ == "__main__":
    unittest.main()
