import os
import tempfile
import unittest
from pathlib import Path

from src.handoff import (
    HandoffStore,
    format_escalation_stats,
    format_transcript,
    get_escalation_stats,
    log_escalation,
    staff_header,
    user_hash,
)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TestTranscript(unittest.TestCase):
    def test_record_and_read(self):
        store = HandoffStore()
        store.record(1, "user", "hello")
        store.record(1, "bot", "hi there")
        self.assertEqual(store.transcript(1), [("user", "hello"), ("bot", "hi there")])

    def test_empty_text_ignored_and_whitespace_collapsed(self):
        store = HandoffStore()
        store.record(1, "user", "   ")
        store.record(1, "user", "a \n  b")
        self.assertEqual(store.transcript(1), [("user", "a b")])

    def test_turn_cap_keeps_latest(self):
        store = HandoffStore(max_turns=3)
        for i in range(6):
            store.record(1, "user", f"m{i}")
        self.assertEqual([t for _, t in store.transcript(1)], ["m3", "m4", "m5"])

    def test_long_turn_is_cut(self):
        store = HandoffStore()
        store.record(1, "user", "x" * 5000)
        self.assertEqual(len(store.transcript(1)[0][1]), 600)

    def test_idle_chats_are_dropped(self):
        clock = Clock()
        store = HandoffStore(idle_seconds=100, clock=clock)
        store.record(1, "user", "old")
        clock.now += 101
        store.record(2, "user", "new")
        self.assertEqual(store.transcript(1), [])
        self.assertEqual(len(store.transcript(2)), 1)

    def test_chats_are_separate(self):
        store = HandoffStore()
        store.record(1, "user", "a")
        store.record(2, "user", "b")
        self.assertEqual(store.transcript(1), [("user", "a")])


class TestSessions(unittest.TestCase):
    def test_open_is_idempotent(self):
        store = HandoffStore()
        first, created = store.open(5, 9, "Ann")
        again, created_again = store.open(5, 9, "Ann")
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertIs(first, again)
        self.assertEqual(store.open_count(), 1)

    def test_find_by_thread_and_by_reply(self):
        store = HandoffStore()
        store.open(5, 9, "Ann")
        store.open(6, 10, "Bob")
        store.attach(5, thread_id=77, header_id=100)
        store.attach(6, thread_id=None, header_id=200)
        store.track(6, 201)
        self.assertEqual(store.find(thread_id=77).chat_id, 5)
        self.assertEqual(store.find(reply_to=200).chat_id, 6)
        self.assertEqual(store.find(reply_to=201).chat_id, 6)
        self.assertIsNone(store.find(thread_id=1))
        self.assertIsNone(store.find(reply_to=999))
        self.assertIsNone(store.find())

    def test_close_drops_session_and_transcript(self):
        store = HandoffStore()
        store.open(5, 9, "Ann")
        store.record(5, "user", "hi")
        closed = store.close(5)
        self.assertEqual(closed.chat_id, 5)
        self.assertIsNone(store.get(5))
        self.assertEqual(store.transcript(5), [])
        self.assertIsNone(store.close(5))

    def test_idle_session_expires(self):
        clock = Clock()
        store = HandoffStore(idle_seconds=100, clock=clock)
        store.open(5, 9, "Ann")
        clock.now += 50
        store.record(5, "user", "still here")
        clock.now += 60  # 110 since open, 60 since last activity
        self.assertIsNotNone(store.get(5))
        clock.now += 50
        self.assertIsNone(store.get(5))

    def test_attach_on_missing_session_is_a_noop(self):
        store = HandoffStore()
        store.attach(1, 2, 3)
        store.track(1, 4)
        self.assertIsNone(store.find(thread_id=2))


class TestFormatting(unittest.TestCase):
    def test_transcript_lines(self):
        text = format_transcript([("user", "hi"), ("bot", "hello"), ("agent", "hey")])
        self.assertEqual(text, "Customer: hi\nBot: hello\nAgent: hey")

    def test_long_transcript_keeps_newest(self):
        turns = [("user", f"message number {i} " + "x" * 50) for i in range(100)]
        text = format_transcript(turns, max_chars=400)
        self.assertLessEqual(len(text), 460)
        self.assertIn("message number 99", text)
        self.assertNotIn("message number 0 ", text)
        self.assertTrue(text.startswith("…"))

    def test_header_mentions_reason_and_transcript(self):
        store = HandoffStore()
        session, _ = store.open(1, 2, "Ann", reason="requested")
        self.assertIn("asked for a person", staff_header(session, [("user", "help")]))
        self.assertIn("Customer: help", staff_header(session, [("user", "help")]))
        session2, _ = store.open(3, 4, "Bob", reason="no_answer")
        self.assertIn("no answer", staff_header(session2, []))
        self.assertIn("no earlier messages", staff_header(session2, []))

    def test_user_hash_is_stable_and_hides_id(self):
        self.assertEqual(user_hash(123), user_hash(123))
        self.assertNotIn("123", user_hash(123))
        self.assertIsNone(user_hash(None))


class TestEscalationLog(unittest.TestCase):
    def test_log_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "escalations.log")
            store = HandoffStore()
            session, _ = store.open(1, 42, "Ann", reason="no_answer")
            turns = [("user", "where is my order"), ("bot", "not sure")]
            log_escalation(path, "opened", session, turns)
            session2, _ = store.open(2, 43, "Bob", reason="requested")
            log_escalation(path, "opened", session2, [])
            log_escalation(path, "closed", session, turns + [("agent", "it ships today")], closed_by="agent")
            stats = get_escalation_stats(path)
            self.assertEqual(stats["opened"], 2)
            self.assertEqual(stats["closed"], 1)
            self.assertEqual(stats["reasons"], {"no_answer": 1, "requested": 1})
            self.assertEqual(stats["closed_by"], {"agent": 1})
            self.assertIn("2 opened", format_escalation_stats(stats))
            raw = "".join(Path(tmp, f).read_text() for f in os.listdir(tmp))
            self.assertIn("it ships today", raw)
            self.assertNotIn('"42"', raw)

    def test_stats_when_empty_or_unset(self):
        self.assertEqual(get_escalation_stats("")["opened"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            stats = get_escalation_stats(os.path.join(tmp, "none.log"))
        self.assertEqual(stats["opened"], 0)
        self.assertIn("none", format_escalation_stats(stats))

    def test_log_failure_never_raises(self):
        store = HandoffStore()
        session, _ = store.open(1, 2, "Ann")
        log_escalation("/proc/definitely/not/writable/x.log", "opened", session, [])


if __name__ == "__main__":
    unittest.main()
