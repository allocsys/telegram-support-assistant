"""ScreenCache (stdlib only)."""
import unittest

from src.screens import ScreenCache


class TestScreenCache(unittest.TestCase):
    def test_builds_once_per_key(self):
        cache = ScreenCache()
        calls = []

        def build():
            calls.append(1)
            return ("text", [])

        self.assertEqual(cache.get(("home",), 1, build), ("text", []))
        cache.get(("home",), 1, build)
        self.assertEqual(len(calls), 1)
        self.assertEqual((cache.hits, cache.builds), (1, 1))

    def test_new_version_drops_everything(self):
        cache = ScreenCache()
        cache.get("a", 1, lambda: "old")
        self.assertEqual(cache.get("a", 2, lambda: "new"), "new")

    def test_clear_forces_rebuild(self):
        cache = ScreenCache()
        cache.get("a", 1, lambda: "old")
        cache.clear()
        self.assertEqual(cache.get("a", 1, lambda: "new"), "new")
        self.assertEqual(cache.builds, 2)

    def test_different_keys_are_independent(self):
        cache = ScreenCache()
        self.assertEqual(cache.get(("p", 0), 1, lambda: "zero"), "zero")
        self.assertEqual(cache.get(("p", 1), 1, lambda: "one"), "one")
        self.assertEqual(cache.get(("p", 0), 1, lambda: "rebuilt"), "zero")


if __name__ == "__main__":
    unittest.main()
