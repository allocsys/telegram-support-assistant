import time
import threading
import unittest

from src.cache import AnswerCache, normalize


class TestCache(unittest.TestCase):
    def test_normalize_collapses_case_and_whitespace(self):
        self.assertEqual(normalize("  What   is  X? "), "what is x?")
        self.assertEqual(normalize(""), "")
        # Full-width characters fold to ASCII, like retrieval does.
        self.assertEqual(normalize("Ｗｈａｔ ｉｓ Ｘ？"), normalize("what is x?"))

    def test_put_get_roundtrip_case_insensitive(self):
        cache = AnswerCache(ttl_seconds=60, max_entries=10)
        cache.put("When open?", "9-6", "llm", "faq.md")
        self.assertEqual(cache.get("when OPEN?"), ("9-6", "llm", "faq.md"))
        self.assertEqual(cache.get("other?"), None)

    def test_expiry(self):
        cache = AnswerCache(ttl_seconds=0, max_entries=10)
        cache.put("q?", "a", "llm")
        time.sleep(0.01)
        self.assertIsNone(cache.get("q?"))

    def test_bounded_evicts_oldest(self):
        cache = AnswerCache(ttl_seconds=60, max_entries=2)
        cache.put("a?", "1", "llm")
        cache.put("b?", "2", "llm")
        cache.put("c?", "3", "llm")
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("a?"))
        self.assertEqual(cache.get("c?"), ("3", "llm", None))

    def test_clear(self):
        cache = AnswerCache()
        cache.put("a?", "1", "llm")
        cache.clear()
        self.assertEqual(len(cache), 0)

    def test_peek_does_not_change_lru_order(self):
        cache = AnswerCache(ttl_seconds=60, max_entries=2)
        cache.put("a", "A", "llm")
        cache.put("b", "B", "llm")
        self.assertTrue(cache.peek("a"))
        self.assertFalse(cache.peek("zzz"))
        cache.put("c", "C", "llm")  # evicts the oldest: "a" (peek did not refresh it)
        self.assertFalse(cache.peek("a"))
        self.assertTrue(cache.peek("b"))

    def test_peek_respects_ttl(self):
        cache = AnswerCache(ttl_seconds=0, max_entries=2)
        cache.put("a", "A", "llm")
        time.sleep(0.02)
        self.assertFalse(cache.peek("a"))

    def test_concurrent_use_is_safe(self):
        cache = AnswerCache(ttl_seconds=60, max_entries=50)
        errors = []

        def hammer(n):
            try:
                for i in range(300):
                    cache.put(f"q{(n * 7 + i) % 80}", "x", "llm")
                    cache.get(f"q{i % 80}")
                    cache.peek(f"q{i % 80}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=hammer, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(cache), 50)


if __name__ == "__main__":
    unittest.main()
