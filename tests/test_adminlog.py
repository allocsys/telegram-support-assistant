import csv
import io
import os
import tempfile
import unittest

from src.adminlog import export_csv, format_log, recent_chats, recent_questions
from src.analytics import _append_jsonl, _monthly_path, log_question


class TestAdminLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.q = os.path.join(self.tmp.name, "questions.log")
        self.u = os.path.join(self.tmp.name, "unanswered.log")
        self.e = os.path.join(self.tmp.name, "escalations.log")

    def ask(self, text, mode="rag", delivered=True):
        log_question(questions_log=self.q, unanswered_log=self.u, question=text, mode=mode, delivered=delivered, best_source="a.md")

    def chat(self, event, user="abc", reason="asked", ts="2026-12-06T10:00:00+00:00", turns=None):
        rec = {"ts": ts, "event": event, "reason": reason, "user": user, "turns": len(turns or []), "transcript": turns or []}
        _append_jsonl(_monthly_path(self.e), rec)

    def test_recent_questions_newest_first_and_limited(self):
        for i in range(5):
            self.ask(f"q{i}")
        got = recent_questions(self.q, 3)
        self.assertEqual([r["question"] for r in got], ["q4", "q3", "q2"])

    def test_missing_or_unset_log_is_empty(self):
        self.assertEqual(recent_questions(self.q), [])
        self.assertEqual(recent_questions(""), [])
        self.assertEqual(recent_chats(self.e), [])
        self.assertEqual(recent_chats(""), [])

    def test_chat_shown_once_from_closed_record(self):
        turns = [{"role": "user", "text": "where is my parcel"}]
        self.chat("opened", turns=turns)
        self.chat("closed", turns=turns, ts="2026-12-06T10:05:00+00:00")
        chats = recent_chats(self.e)
        self.assertEqual(len(chats), 1)
        self.assertEqual(chats[0]["event"], "closed")

    def test_unclosed_chat_still_listed(self):
        self.chat("opened", user="zzz")
        chats = recent_chats(self.e)
        self.assertEqual([c["user"] for c in chats], ["zzz"])

    def test_format_log_icons_and_no_user_id(self):
        self.ask("how do I reset?")
        self.ask("what is the moon", mode="fallback")
        self.chat("closed", turns=[{"role": "user", "text": "need help please"}])
        text = format_log(recent_questions(self.q), recent_chats(self.e))
        self.assertIn("✅", text)
        self.assertIn("❓", text)
        self.assertIn("need help please", text)
        self.assertIn("user abc", text)
        self.assertIn("/log export", text)

    def test_format_log_without_chats_section_when_off(self):
        self.assertNotIn("live-agent", format_log([], None))
        self.assertIn("None yet", format_log([], None))

    def test_format_log_stays_under_telegram_limit(self):
        for _ in range(10):
            self.ask("x" * 4000)
        self.assertLessEqual(len(format_log(recent_questions(self.q, 50))), 4000)

    def test_export_csv_rows_and_formula_guard(self):
        self.ask("=HYPERLINK(\"http://evil\")")
        self.ask("normal question")
        self.chat("closed", turns=[{"role": "user", "text": "hi"}, {"role": "agent", "text": "hello"}])
        data = export_csv(self.q, self.e)
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(rows[0], ["type", "time", "status", "detail"])
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[1][3].startswith("'="))
        self.assertEqual(rows[3][0], "chat")
        self.assertIn("agent: hello", rows[3][3])

    def test_export_csv_empty(self):
        rows = list(csv.reader(io.StringIO(export_csv(self.q, self.e).decode("utf-8-sig"))))
        self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
