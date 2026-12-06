import os
import tempfile
import unittest

from src.analytics import _monthly_path, get_stats, log_question, read_jsonl


class TestAnalytics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.q = os.path.join(self.tmp.name, "questions.log")
        self.u = os.path.join(self.tmp.name, "unanswered.log")

    def tearDown(self):
        self.tmp.cleanup()

    def _log(self, **kw):
        kw.setdefault("questions_log", self.q)
        kw.setdefault("unanswered_log", self.u)
        log_question(**kw)

    def test_counts_answered_unanswered_failed(self):
        self._log(question="when open?", mode="llm", delivered=True, best_source="faq.md")
        self._log(question="cats?", mode="fallback", delivered=True, best_source=None)
        self._log(question="cats?", mode="fallback", delivered=True, best_source=None)
        self._log(question="dogs?", mode="fallback", delivered=True, best_source=None)
        self._log(question="when open?", mode="llm", delivered=False, best_source="faq.md")
        stats = get_stats(self.q, self.u)
        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["answered"], 1)
        self.assertEqual(stats["unanswered"], 3)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["top_unanswered"][0], {"question": "cats?", "count": 2})
        # Logs rotate monthly: the unanswered file is unanswered-YYYY-MM.log.
        self.assertEqual(len(read_jsonl(_monthly_path(self.u))), 3)

    def test_monthly_path_inserts_current_month(self):
        from datetime import datetime, timezone

        self.assertTrue(_monthly_path("data/questions.log", datetime(2026, 11, 5, tzinfo=timezone.utc)).endswith("questions-2026-11.log"))

    def test_missing_logs_are_zero(self):
        self.assertEqual(
            get_stats(self.q, self.u),
            {"up": 0, "down": 0, "total": 0, "answered": 0, "unanswered": 0, "failed": 0, "top_unanswered": []},
        )

    def test_corrupt_lines_skipped(self):
        # get_stats reads the current month's rotated file.
        with open(_monthly_path(self.q), "w", encoding="utf-8") as f:
            f.write('{"question": "a?", "status": "answered", "mode": "llm"}\n')
            f.write("NOT JSON\n")
            f.write("[1, 2, 3]\n")
            f.write('"just a string"\n')
            f.write('{"question": "b?", "status": "unanswered", "mode": "fallback"}\n')
        stats = get_stats(self.q, self.u)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["answered"], 1)
        self.assertEqual(stats["unanswered"], 1)


if __name__ == "__main__":
    unittest.main()
