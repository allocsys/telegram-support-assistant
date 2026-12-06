import os
import tempfile
import unittest

from src.config import load_config
from src.rag import FAQBot


class TestFAQBot(unittest.TestCase):
    def setUp(self):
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
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
        })

    def tearDown(self):
        self.tmp.cleanup()

    def test_extractive_answer_from_docs(self):
        bot = FAQBot(self.config)
        ans = bot.answer("when are you open?")
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("9am to 6pm", ans.text)

    def test_unknown_question_is_fallback(self):
        bot = FAQBot(self.config)
        ans = bot.answer("what is the meaning of life?")
        self.assertEqual(ans.mode, "fallback")
        self.assertEqual(ans.text, self.config.unknown_reply)

    def test_llm_answer_uses_fake_chat(self):
        bot = FAQBot(self.config)
        ans = bot.answer("when are you open?", chat=lambda prompt: "Open 9 to 6.")
        self.assertEqual(ans.mode, "llm")
        self.assertIn("Open 9 to 6", ans.text)

    def test_gemini_cascade_is_the_default_chat(self):
        bot = FAQBot(self.config)
        calls = []

        def cascade(prompt):
            calls.append(prompt)
            return "Open 9 to 6."

        bot.cascade_chat = cascade
        ans = bot.answer("when are you open?")
        self.assertEqual(ans.mode, "llm")
        self.assertEqual(len(calls), 1)

    def test_gemini_keys_build_a_cascade(self):
        config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "GEMINI_API_KEYS": "k1,k2",
        })
        self.assertIsNotNone(FAQBot(config).cascade_chat)
        self.assertIsNone(FAQBot(self.config).cascade_chat)

    def test_answer_is_cached(self):
        bot = FAQBot(self.config)
        first = bot.answer("when are you open?")
        calls = {"n": 0}

        def chat(prompt):
            calls["n"] += 1
            return "Open 9 to 6."

        # Same question again: cache hit, chat not called.
        bot.cache.clear()
        bot.answer("when are you open?", chat=chat)
        self.assertEqual(calls["n"], 1)
        cached = bot.answer("when are you open?", chat=chat)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(first.mode, "extractive")
        # The cached answer still carries its source for logging.
        self.assertEqual(cached.source, "faq.md")

    def test_fingerprint_ignores_logs_and_chroma_dir(self):
        from src.corpus import fingerprint

        bot = FAQBot(self.config)
        before = bot.docs_fingerprint
        # Appending to a log must not invalidate the vector index.
        with open(os.path.join(self.dir, "questions.log"), "a") as f:
            f.write('{"question": "x?"}\n')
        # Nor must files inside the Chroma directory.
        chroma = os.path.join(self.dir, "chroma")
        os.makedirs(chroma, exist_ok=True)
        with open(os.path.join(chroma, "something.bin"), "w") as f:
            f.write("index data")
        self.assertEqual(
            fingerprint(self.dir, exclude_dirs=(chroma,)), before
        )
        # But a real document change must change it.
        with open(os.path.join(self.dir, "faq.md"), "a") as f:
            f.write("\n## New?\nSomething new.\n")
        self.assertNotEqual(fingerprint(self.dir, exclude_dirs=(chroma,)), before)

    def test_reload_picks_up_new_docs(self):
        bot = FAQBot(self.config)
        with open(os.path.join(self.dir, "shipping.md"), "w", encoding="utf-8") as f:
            f.write("Shipping is free over $50.")
        count = bot.reload()
        self.assertGreaterEqual(count, 2)
        ans = bot.answer("is shipping free?")
        self.assertIn("free over $50", ans.text)

    def test_empty_docs_dir_raises(self):
        empty = tempfile.TemporaryDirectory()
        cfg = load_config({"BOT_TOKEN": "tok", "DOCS_DIR": empty.name})
        with self.assertRaisesRegex(ValueError, "No readable documents"):
            FAQBot(cfg)
        empty.cleanup()

    def test_reload_keeps_old_index_when_new_docs_fail(self):
        bot = FAQBot(self.config)
        # Point the bot at an empty dir and reload: it must raise, and the
        # old chunks must still answer.
        bot.config.docs_dir = os.path.join(self.dir, "missing")
        with self.assertRaises(ValueError):
            bot.reload()
        ans = bot.answer("when are you open?")
        self.assertIn("9am to 6pm", ans.text)

    def test_sample_questions_lists_doc_headings(self):
        bot = FAQBot(self.config)
        out = bot.sample_questions()
        self.assertIn("I can answer things like:", out)
        self.assertIn("• What are your opening hours?", out)
        self.assertIn("• How do I book?", out)

    def test_busy_limiter_degrades_to_the_verbatim_chunk(self):
        from src.limiter import LLMLimiter

        bot = FAQBot(self.config)
        bot.limiter = LLMLimiter(max_concurrent=1, queue_limit=0, queue_wait_s=0)
        bot.limiter.acquire()  # every slot taken, no queue
        calls = []
        ans = bot.answer("when are you open?", chat=lambda prompt: calls.append(prompt) or "Open 9 to 6.")
        self.assertEqual(calls, [])  # the LLM was never reached
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("9am to 6pm", ans.text)

    def test_llm_calls_run_inside_a_limiter_slot(self):
        bot = FAQBot(self.config)
        seen = []
        bot.cascade_chat = lambda prompt: seen.append(bot.limiter.active) or "Open 9 to 6."
        bot.answer("when are you open?")
        self.assertEqual(seen, [1])
        self.assertEqual(bot.limiter.active, 0)

    def test_llm_busy_only_when_saturated_uncached_and_llm_configured(self):
        bot = FAQBot(self.config)
        self.assertFalse(bot.llm_busy("when are you open?"))  # no LLM configured
        bot.cascade_chat = lambda prompt: "Open 9 to 6."
        self.assertFalse(bot.llm_busy("when are you open?"))  # free slots
        for _ in range(bot.limiter.max_concurrent):
            bot.limiter.acquire()
        self.assertTrue(bot.llm_busy("when are you open?"))
        bot.cache.put("when are you open?", "cached", "llm")
        self.assertFalse(bot.llm_busy("when are you open?"))  # cache hit needs no slot

    def test_openai_only_path_uses_limiter_and_configured_retries(self):
        from unittest import mock

        config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MAX_RETRIES": "5",
            "CHROMA_DIR": os.path.join(self.dir, "chroma"),
        })
        client = mock.Mock()
        client.invoke.return_value = mock.Mock(content="Open 9 to 6.")
        with mock.patch("src.rag.make_chat", return_value=client) as made, \
                mock.patch("src.rag.vector_search_available", return_value=False):
            bot = FAQBot(config)
            first = bot.answer("when are you open?")
            bot.cache.clear()
            bot.answer("when are you open?")
        self.assertEqual(first.mode, "llm")
        made.assert_called_once_with(config.openai_model, "sk-test", 5)  # client is cached
        self.assertEqual(client.invoke.call_count, 2)
        self.assertEqual(bot.limiter.active, 0)


    # --- follow-up questions (conversation memory) ---

    BOOK_PREVIOUS = {"question": "How do I book?", "answer": "Send /book in this chat and pick a time."}

    def test_follow_up_with_no_match_alone_falls_back_without_llm(self):
        bot = FAQBot(self.config)
        # "is it free?" matches nothing by itself, and without an LLM
        # there is no judge to check whether the previous topic's chunk
        # covers it — so the honest answer is the fallback, not the
        # booking chunk.
        ans = bot.answer("is it free?", previous=self.BOOK_PREVIOUS)
        self.assertEqual(ans.mode, "fallback")
        self.assertEqual(ans.text, self.config.unknown_reply)

    def test_follow_up_with_no_match_alone_uses_previous_topic_with_llm(self):
        bot = FAQBot(self.config)
        # Same question, but with an LLM: the combined retry finds the
        # booking chunk, the model judges it covers the question, and its
        # reply shares tokens with the excerpt, so it is kept as an LLM
        # answer.
        ans = bot.answer(
            "is it free?",
            chat=lambda prompt: "Send /book in this chat and pick a time.",
            previous=self.BOOK_PREVIOUS,
        )
        self.assertEqual(ans.mode, "llm")
        self.assertIn("Send /book", ans.text)

    def test_follow_up_about_uncovered_topic_falls_back_in_both_modes(self):
        bot = FAQBot(self.config)
        hours_previous = {"question": "What are your opening hours?", "answer": "We are open from 9am to 6pm."}
        extractive = bot.answer("and what about delivery?", previous=hours_previous)
        self.assertEqual(extractive.mode, "fallback")
        # In LLM mode the combined retry feeds the hours chunk to the
        # model, but a model that judges correctly returns the unknown
        # reply for a delivery question — the excerpts do not cover it.
        # A fresh bot: the cache does not distinguish modes, and the
        # extractive call above already cached this follow-up as fallback.
        llm_bot = FAQBot(self.config)
        prompts = []
        llm = llm_bot.answer(
            "and what about delivery?",
            chat=lambda prompt: prompts.append(prompt) or self.config.unknown_reply,
            previous=hours_previous,
        )
        self.assertEqual(llm.mode, "fallback")
        self.assertIn("What are your opening hours?", prompts[0])  # the retry happened

    def test_follow_up_prompt_carries_previous_question_not_answer(self):
        bot = FAQBot(self.config)
        prompts = []
        ans = bot.answer(
            "is it free?",
            chat=lambda prompt: prompts.append(prompt) or "Send /book in this chat and pick a time.",
            previous=self.BOOK_PREVIOUS,
        )
        self.assertEqual(ans.mode, "llm")
        self.assertIn("Previous question: How do I book?", prompts[0])
        self.assertNotIn("Previous answer", prompts[0])
        self.assertIn("Question: is it free?", prompts[0])

    def test_standalone_question_ignores_previous_exchange(self):
        bot = FAQBot(self.config)
        prompts = []
        ans = bot.answer(
            "when are you open?",
            chat=lambda prompt: prompts.append(prompt) or "Open 9 to 6.",
            previous=self.BOOK_PREVIOUS,
        )
        self.assertEqual(ans.mode, "llm")
        self.assertNotIn("Previous question", prompts[0])

    def test_standalone_question_with_this_is_not_a_follow_up(self):
        bot = FAQBot(self.config)
        hours_previous = {"question": "What are your opening hours?", "answer": "We are open from 9am to 6pm."}
        ans = bot.answer("Is this service available in my country?", previous=hours_previous)
        self.assertEqual(ans.mode, "fallback")

    def test_same_follow_up_after_different_exchange_gives_different_answer(self):
        bot = FAQBot(self.config)
        bot.answer("How do I book?")
        booking = bot.answer(
            "is it free?",
            chat=lambda prompt: "Send /book in this chat and pick a time.",
            previous=self.BOOK_PREVIOUS,
        )
        self.assertEqual(booking.mode, "llm")
        self.assertIn("Send /book", booking.text)
        bot.answer("when are you open?")
        hours = bot.answer(
            "is it free?",
            chat=lambda prompt: "We are open from 9am to 6pm, Monday to Friday.",
            previous={"question": "What are your opening hours?", "answer": "We are open from 9am to 6pm."},
        )
        self.assertEqual(hours.mode, "llm")
        self.assertIn("9am to 6pm", hours.text)

    def test_grounding_still_holds_for_a_follow_up(self):
        bot = FAQBot(self.config)
        # Invented reply sharing no token with the excerpts: downgraded
        # to the best chunk verbatim, even with memory in play.
        ans = bot.answer(
            "is it free?",
            chat=lambda prompt: "Refunds take 90 days and need a manager approval.",
            previous=self.BOOK_PREVIOUS,
        )
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("Send /book", ans.text)


if __name__ == "__main__":
    unittest.main()
