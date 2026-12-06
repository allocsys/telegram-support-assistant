import unittest

from src.memory import ConversationMemory, conversation_key, is_follow_up


class TestIsFollowUp(unittest.TestCase):
    def test_continuations_and_pronouns(self):
        prev = {"question": "How do I book?", "answer": "Send /book."}
        self.assertTrue(is_follow_up("and what about refunds?", prev))
        self.assertTrue(is_follow_up("what about refunds?", prev))
        self.assertTrue(is_follow_up("is it free?", prev))
        self.assertTrue(is_follow_up("how much is that?", prev))
        self.assertTrue(is_follow_up("و قیمتش؟", prev))  # Persian "and its price?"

    def test_standalone_questions_are_not_follow_ups(self):
        prev = {"question": "How do I book?", "answer": "Send /book."}
        self.assertFalse(is_follow_up("what are your opening hours?", prev))
        self.assertFalse(is_follow_up("refund policy", prev))
        # "this", "so", "then" and "what if" start ordinary standalone
        # questions and must not misfire.
        self.assertFalse(is_follow_up("Is this service available in my country?", prev))
        self.assertFalse(is_follow_up("So what are your hours?", prev))
        self.assertFalse(is_follow_up("What if I need to cancel?", prev))
        # "وضعیت" starts with و but is not the conjunction.
        self.assertFalse(is_follow_up("وضعیت سفارشم چیست؟", prev))
        self.assertFalse(is_follow_up("and what about refunds?", None))
        self.assertFalse(is_follow_up("", prev))


class TestConversationMemory(unittest.TestCase):
    def test_remembers_one_exchange_per_user_and_forgets_after_ttl(self):
        now = [1000.0]
        memory = ConversationMemory(ttl_seconds=60, now=lambda: now[0])
        self.assertIsNone(memory.recall(7))
        memory.remember(7, "How do I book?", "Send /book.")
        self.assertEqual(
            memory.recall(7),
            {"question": "How do I book?", "answer": "Send /book."},
        )
        now[0] += 61
        self.assertIsNone(memory.recall(7))
        self.assertEqual(len(memory), 0)

    def test_per_user_and_evicts_least_recently_used_past_the_cap(self):
        memory = ConversationMemory(max_users=2)
        memory.remember(1, "q1", "a1")
        memory.remember(2, "q2", "a2")
        memory.recall(1)  # user 1 is active again — not the eviction candidate
        memory.remember(3, "q3", "a3")
        self.assertEqual(len(memory), 2)
        self.assertEqual(memory.recall(1)["question"], "q1")
        self.assertIsNone(memory.recall(2))  # stale user 2 evicted, not active user 1
        self.assertEqual(memory.recall(3)["question"], "q3")

    def test_remembering_again_replaces_the_old_exchange(self):
        memory = ConversationMemory()
        memory.remember(1, "q1", "a1")
        memory.remember(1, "q2", "a2")
        self.assertEqual(memory.recall(1), {"question": "q2", "answer": "a2"})
        self.assertEqual(len(memory), 1)
        memory.clear()
        self.assertEqual(len(memory), 0)


class TestConversationKey(unittest.TestCase):
    def test_outside_topics_the_key_is_chat_and_user(self):
        self.assertEqual(conversation_key(10, 7), (10, 7))
        self.assertEqual(conversation_key(10, 7, None), (10, 7))

    def test_inside_a_topic_the_key_carries_the_topic(self):
        self.assertEqual(conversation_key(10, 7, 55), (10, 55, 7))
        self.assertNotEqual(conversation_key(10, 7, 55), conversation_key(10, 7, 56))
        self.assertNotEqual(conversation_key(10, 7, 55), conversation_key(10, 7))

    def test_unknown_chat_or_user_falls_back_to_the_user_id(self):
        self.assertEqual(conversation_key(None, 7, 55), 7)
        self.assertIsNone(conversation_key(10, None, 55))

    def test_topics_do_not_share_context(self):
        memory = ConversationMemory()
        memory.remember(conversation_key(10, 7, 55), "How do I book?", "Send a message.")
        self.assertIsNone(memory.recall(conversation_key(10, 7, 56)))
        self.assertIsNone(memory.recall(conversation_key(10, 7)))
        self.assertEqual(memory.recall(conversation_key(10, 7, 55))["question"], "How do I book?")


if __name__ == "__main__":
    unittest.main()
