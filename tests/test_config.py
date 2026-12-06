import unittest

from src.config import load_config


class TestConfig(unittest.TestCase):
    def test_requires_bot_token(self):
        with self.assertRaisesRegex(ValueError, "BOT_TOKEN"):
            load_config({})

    def test_defaults(self):
        cfg = load_config({"BOT_TOKEN": "tok"})
        self.assertEqual(cfg.bot_token, "tok")
        self.assertEqual(cfg.openai_api_key, "")
        self.assertEqual(cfg.docs_dir, "data")
        self.assertEqual(cfg.min_score, 0.25)
        self.assertEqual(cfg.top_k, 3)
        self.assertEqual(cfg.admin_ids, set())
        self.assertTrue(cfg.show_sources)

    def test_parses_admin_ids_and_numbers(self):
        cfg = load_config({
            "BOT_TOKEN": "tok",
            "ADMIN_IDS": "123, 456",
            "MIN_SCORE": "0.5",
            "TOP_K": "5",
            "SHOW_SOURCES": "false",
        })
        self.assertEqual(cfg.admin_ids, {123, 456})
        self.assertEqual(cfg.min_score, 0.5)
        self.assertEqual(cfg.top_k, 5)
        self.assertFalse(cfg.show_sources)

    def test_bad_admin_id_and_number_raise(self):
        with self.assertRaises(ValueError):
            load_config({"BOT_TOKEN": "tok", "ADMIN_IDS": "abc"})
        with self.assertRaises(ValueError):
            load_config({"BOT_TOKEN": "tok", "MIN_SCORE": "high"})

    def test_range_validation_rejects_nonsense(self):
        with self.assertRaisesRegex(ValueError, "MIN_SCORE"):
            load_config({"BOT_TOKEN": "tok", "MIN_SCORE": "0"})
        with self.assertRaisesRegex(ValueError, "MIN_SCORE"):
            load_config({"BOT_TOKEN": "tok", "MIN_SCORE": "-1"})
        with self.assertRaisesRegex(ValueError, "TOP_K"):
            load_config({"BOT_TOKEN": "tok", "TOP_K": "0"})
        with self.assertRaisesRegex(ValueError, "CHUNK_CHARS"):
            load_config({"BOT_TOKEN": "tok", "CHUNK_CHARS": "0"})
        with self.assertRaisesRegex(ValueError, "CHUNK_OVERLAP"):
            load_config({"BOT_TOKEN": "tok", "CHUNK_CHARS": "100", "CHUNK_OVERLAP": "100"})
        with self.assertRaisesRegex(ValueError, "CACHE_MAX_ENTRIES"):
            load_config({"BOT_TOKEN": "tok", "CACHE_MAX_ENTRIES": "0"})

    def test_gemini_defaults_and_keys(self):
        cfg = load_config({"BOT_TOKEN": "tok"})
        self.assertEqual(cfg.gemini_keys, [])
        self.assertEqual(
            cfg.gemini_models,
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"],
        )
        cfg = load_config({"BOT_TOKEN": "tok", "GEMINI_API_KEYS": " k1, k2 ,,k3 "})
        self.assertEqual(cfg.gemini_keys, ["k1", "k2", "k3"])
        cfg = load_config({"BOT_TOKEN": "tok", "GEMINI_API_KEY": "solo"})
        self.assertEqual(cfg.gemini_keys, ["solo"])

    def test_gemini_primary_override_is_not_duplicated(self):
        cfg = load_config({
            "BOT_TOKEN": "tok",
            "GEMINI_MODEL": "gemini-3.6-flash",
        })
        self.assertEqual(cfg.gemini_models[0], "gemini-3.6-flash")
        self.assertEqual(cfg.gemini_models.count("gemini-3.6-flash"), 1)

    def test_whitespace_unknown_reply_falls_back_to_default(self):
        cfg = load_config({"BOT_TOKEN": "tok", "UNKNOWN_REPLY": "   "})
        self.assertIn("isn't in the documents", cfg.unknown_reply)

    def test_llm_limiter_defaults(self):
        cfg = load_config({"BOT_TOKEN": "tok"})
        self.assertEqual(cfg.llm_max_concurrent, 4)
        self.assertEqual(cfg.llm_queue_limit, 20)
        self.assertEqual(cfg.llm_queue_wait_ms, 25000)
        self.assertEqual(cfg.concurrent_updates, 16)
        self.assertEqual(cfg.openai_max_retries, 2)

    def test_llm_limiter_overrides(self):
        cfg = load_config({
            "BOT_TOKEN": "tok",
            "LLM_MAX_CONCURRENT": "2",
            "LLM_QUEUE_LIMIT": "0",
            "LLM_QUEUE_WAIT_MS": "1500",
            "CONCURRENT_UPDATES": "8",
            "OPENAI_MAX_RETRIES": "0",
        })
        self.assertEqual(
            (cfg.llm_max_concurrent, cfg.llm_queue_limit, cfg.llm_queue_wait_ms, cfg.concurrent_updates, cfg.openai_max_retries),
            (2, 0, 1500, 8, 0),
        )

    def test_llm_limiter_rejects_bad_values(self):
        for name, value in (
            ("LLM_MAX_CONCURRENT", "0"),
            ("LLM_QUEUE_LIMIT", "-1"),
            ("LLM_QUEUE_WAIT_MS", "-5"),
            ("CONCURRENT_UPDATES", "0"),
            ("OPENAI_MAX_RETRIES", "-1"),
            ("LLM_MAX_CONCURRENT", "many"),
        ):
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    load_config({"BOT_TOKEN": "tok", name: value})


if __name__ == "__main__":
    unittest.main()
