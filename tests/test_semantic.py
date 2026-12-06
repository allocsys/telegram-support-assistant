"""Semantic answer cache: embedder, cache, and the FAQBot integration. No network."""
import json
import math
import os
import tempfile
import unittest
from unittest import mock

from src.config import load_config
from src.embedding import EMBED_DIMENSIONS, make_embedder
from src.rag import FAQBot
from src.semantic import SemanticCache


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


class FakeHttp:
    """Stands in for the HTTP POST helper: replays scripted (status, body) replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        status, payload = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return status, json.dumps(payload)


OK = (200, {"embedding": {"values": [3.0, 4.0]}})


class TestEmbedder(unittest.TestCase):
    def test_returns_a_unit_vector_and_sends_the_expected_request(self):
        http = FakeHttp(OK)
        embed = make_embedder(gemini_keys=["k1"], http_post=http)
        self.assertEqual(embed("What are your hours?"), [0.6, 0.8])
        url, headers, body = http.calls[0]
        self.assertTrue(url.endswith("/models/gemini-embedding-001:embedContent"))
        self.assertEqual(headers["x-goog-api-key"], "k1")
        self.assertEqual(body["model"], "models/gemini-embedding-001")
        self.assertEqual(body["content"]["parts"][0]["text"], "What are your hours?")
        self.assertEqual(body["taskType"], "SEMANTIC_SIMILARITY")
        self.assertEqual(body["outputDimensionality"], EMBED_DIMENSIONS)

    def test_empty_text_or_no_keys_makes_no_call(self):
        http = FakeHttp(OK)
        self.assertIsNone(make_embedder(gemini_keys=["k1"], http_post=http)("   "))
        self.assertIsNone(make_embedder(gemini_keys=[], http_post=http)("hello"))
        self.assertEqual(http.calls, [])

    def test_failure_returns_none_and_pauses_instead_of_retrying_every_question(self):
        now = [100.0]
        http = FakeHttp((503, {"error": {"message": "overloaded"}}))
        embed = make_embedder(gemini_keys=["k1"], http_post=http, clock=lambda: now[0])
        self.assertIsNone(embed("one"))
        calls_after_first = len(http.calls)
        self.assertIsNone(embed("two"))  # paused: no new call
        self.assertEqual(len(http.calls), calls_after_first)
        now[0] += 31  # pause is over
        self.assertIsNone(embed("three"))
        self.assertGreater(len(http.calls), calls_after_first)

    def test_rate_limit_tries_the_next_key(self):
        http = FakeHttp((429, {"error": {"message": "quota. Please retry in 10s"}}), OK)
        embed = make_embedder(gemini_keys=["k1", "k2"], http_post=http)
        self.assertEqual(embed("hello"), [0.6, 0.8])
        self.assertEqual([c[1]["x-goog-api-key"] for c in http.calls], ["k1", "k2"])

    def test_rejected_optional_fields_fall_back_to_the_plain_body(self):
        http = FakeHttp((400, {"error": {"message": "Unknown name \"taskType\": Cannot find field."}}), OK)
        embed = make_embedder(gemini_keys=["k1"], http_post=http)
        self.assertEqual(embed("hello"), [0.6, 0.8])
        self.assertIn("taskType", http.calls[0][2])
        self.assertNotIn("taskType", http.calls[1][2])
        embed("again")  # remembered: the plain body is used from now on
        self.assertNotIn("taskType", http.calls[2][2])

    def test_reply_without_values_is_a_failure_not_an_exception(self):
        embed = make_embedder(gemini_keys=["k1"], http_post=FakeHttp((200, {"embedding": {}})))
        self.assertIsNone(embed("hello"))


class TestSemanticCache(unittest.TestCase):
    ANSWER = ("We are open 9am to 6pm.", "llm", "hours.md")

    def test_close_vector_with_the_same_chunk_hits(self):
        cache = SemanticCache(threshold=0.9)
        cache.put(unit(1, 0), "chunk-a", *self.ANSWER)
        match = cache.find(unit(1, 0.1), "chunk-a")
        self.assertEqual(match.answer, self.ANSWER)
        self.assertGreater(match.score, 0.9)

    def test_close_vector_with_a_different_chunk_misses(self):
        cache = SemanticCache(threshold=0.9)
        cache.put(unit(1, 0), "chunk-a", *self.ANSWER)
        match = cache.find(unit(1, 0.1), "chunk-b")
        self.assertIsNone(match.answer)

    def test_distant_vector_misses_but_reports_the_score(self):
        cache = SemanticCache(threshold=0.9)
        cache.put(unit(1, 0), "chunk-a", *self.ANSWER)
        match = cache.find(unit(1, 1), "chunk-a")
        self.assertIsNone(match.answer)
        self.assertAlmostEqual(match.score, math.sqrt(0.5), places=3)

    def test_entries_expire(self):
        cache = SemanticCache(ttl_seconds=60, threshold=0.9)
        with mock.patch("src.semantic.time.time", return_value=1000.0):
            cache.put(unit(1, 0), "chunk-a", *self.ANSWER)
        with mock.patch("src.semantic.time.time", return_value=1030.0):
            self.assertIsNotNone(cache.find(unit(1, 0), "chunk-a").answer)
        with mock.patch("src.semantic.time.time", return_value=1100.0):
            self.assertIsNone(cache.find(unit(1, 0), "chunk-a").answer)
            self.assertEqual(len(cache), 0)

    def test_oldest_entry_is_dropped_over_the_limit(self):
        cache = SemanticCache(max_entries=2, threshold=0.9)
        cache.put(unit(1, 0, 0), "a", "one", "llm")
        cache.put(unit(0, 1, 0), "a", "two", "llm")
        cache.put(unit(0, 0, 1), "a", "three", "llm")
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.find(unit(1, 0, 0), "a").answer)

    def test_near_identical_entry_is_replaced_not_duplicated(self):
        cache = SemanticCache(threshold=0.9)
        cache.put(unit(1, 0), "a", "old", "llm")
        cache.put(unit(1, 0.01), "a", "new", "llm")
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.find(unit(1, 0), "a").answer[0], "new")

    def test_clear(self):
        cache = SemanticCache()
        cache.put(unit(1, 0), "a", "x", "llm")
        cache.clear()
        self.assertEqual(len(cache), 0)


class TestFAQBotSemanticCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmp.name, "hours.md"), "w", encoding="utf-8") as f:
            f.write("## What are your opening hours?\nWe are open from 9am to 6pm, Monday to Friday.\n")
        with open(os.path.join(self.tmp.name, "booking.md"), "w", encoding="utf-8") as f:
            f.write("## How do I book?\nSend /book in this chat and pick a time to book a slot.\n")
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.tmp.name,
            "GEMINI_API_KEYS": "k1",
            "QUESTIONS_LOG": os.path.join(self.tmp.name, "q.log"),
            "UNANSWERED_LOG": os.path.join(self.tmp.name, "u.log"),
            "FEEDBACK_LOG": os.path.join(self.tmp.name, "f.log"),
            "CHROMA_DIR": os.path.join(self.tmp.name, "chroma"),
        })
        self.bot = FAQBot(self.config)
        self.llm_calls = 0
        self.vectors = {}
        self.bot.embedder = lambda text: self.vectors.get(" ".join(text.lower().split()))

    def tearDown(self):
        self.tmp.cleanup()

    def chat(self, prompt):
        self.llm_calls += 1
        return "We are open from 9am to 6pm, Monday to Friday."

    def test_enabled_only_with_a_gemini_key(self):
        self.assertIsNotNone(self.bot.semantic)
        no_key = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.tmp.name})
        self.assertIsNone(FAQBot(no_key).semantic)
        off = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.tmp.name, "GEMINI_API_KEYS": "k1", "SEMANTIC_CACHE": "off"})
        self.assertIsNone(FAQBot(off).semantic)

    def test_paraphrase_reuses_the_answer_without_an_llm_call(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        self.vectors["opening hours please"] = unit(1, 0.05)
        first = self.bot.answer("What are your opening hours?", chat=self.chat)
        second = self.bot.answer("opening hours please", chat=self.chat)
        self.assertEqual(first.mode, "llm")
        self.assertEqual(self.llm_calls, 1)
        self.assertEqual(second.text, first.text)
        self.assertEqual(second.mode, "llm")

    def test_a_hit_is_also_stored_in_the_exact_cache(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        self.vectors["opening hours please"] = unit(1, 0.05)
        self.bot.answer("What are your opening hours?", chat=self.chat)
        self.bot.answer("opening hours please", chat=self.chat)
        self.bot.embedder = mock.Mock(side_effect=AssertionError("embedder must not be called on an exact hit"))
        self.bot.answer("Opening hours please", chat=self.chat)
        self.assertEqual(self.llm_calls, 1)

    def test_distant_question_still_calls_the_llm(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        self.vectors["opening hours please"] = unit(1, 1)
        self.bot.answer("What are your opening hours?", chat=self.chat)
        self.bot.answer("opening hours please", chat=self.chat)
        self.assertEqual(self.llm_calls, 2)

    def test_similar_vector_but_other_chunk_is_not_reused(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        self.vectors["how can i book a slot?"] = unit(1, 0.01)
        self.bot.answer("What are your opening hours?", chat=self.chat)
        self.bot.answer("How can I book a slot?", chat=self.chat)
        self.assertEqual(self.llm_calls, 2)

    def test_embedding_failure_falls_back_to_the_normal_path(self):
        self.bot.embedder = lambda text: None
        first = self.bot.answer("What are your opening hours?", chat=self.chat)
        self.bot.answer("opening hours please", chat=self.chat)
        self.assertEqual(first.mode, "llm")
        self.assertEqual(self.llm_calls, 2)

    def test_refusals_and_fallbacks_are_not_stored(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        result = self.bot.answer("What are your opening hours?", chat=lambda prompt: "I don't know.")
        self.assertEqual(result.mode, "fallback")
        self.assertEqual(len(self.bot.semantic), 0)

    def test_no_embedding_call_without_retrieved_chunks(self):
        self.bot.embedder = mock.Mock(side_effect=AssertionError("no chunks: nothing to embed"))
        result = self.bot.answer("zzzz qqqq xxxx", chat=self.chat)
        self.assertEqual(result.mode, "fallback")
        self.assertEqual(self.llm_calls, 0)

    def test_no_semantic_cache_without_an_llm_or_gemini_key(self):
        # Without a Gemini key the cache and embedder are never created, so
        # extractive answers cannot touch embeddings at all.
        bot = FAQBot(load_config({"BOT_TOKEN": "tok", "DOCS_DIR": self.tmp.name}))
        self.assertIsNone(bot.semantic)
        self.assertIsNone(bot.embedder)
        self.assertEqual(bot.answer("What are your opening hours?").mode, "extractive")

    def test_reload_clears_the_semantic_cache(self):
        self.vectors["what are your opening hours?"] = unit(1, 0)
        self.bot.answer("What are your opening hours?", chat=self.chat)
        self.assertEqual(len(self.bot.semantic), 1)
        self.bot.reload()
        self.assertEqual(len(self.bot.semantic), 0)


if __name__ == "__main__":
    unittest.main()
