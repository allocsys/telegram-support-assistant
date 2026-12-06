"""GROUP_MODE: config parsing and the open-group-message rule (stdlib only)."""
import unittest

from src.commands import is_open_group_message
from src.config import load_config


class TestGroupMode(unittest.TestCase):
    def test_default_is_questions_and_unknown_values_are_rejected(self):
        self.assertEqual(load_config({"BOT_TOKEN": "t"}).group_mode, "questions")
        self.assertEqual(load_config({"BOT_TOKEN": "t", "GROUP_MODE": " Mention "}).group_mode, "mention")
        self.assertEqual(load_config({"BOT_TOKEN": "t", "GROUP_MODE": " Questions "}).group_mode, "questions")
        self.assertEqual(load_config({"BOT_TOKEN": "t", "GROUP_MODE": "all"}).group_mode, "all")
        with self.assertRaisesRegex(ValueError, "GROUP_MODE must be"):
            load_config({"BOT_TOKEN": "t", "GROUP_MODE": "everything"})

    def test_open_group_message_rules(self):
        def check(text, mode, chat_type="supergroup"):
            return is_open_group_message(chat_type=chat_type, text=text, group_mode=mode)

        self.assertFalse(check("when open?", "mention"))
        self.assertTrue(check("when open?", "questions"))
        self.assertFalse(check("see you at nine", "questions"))
        self.assertTrue(check("see you at nine", "all"))
        self.assertFalse(check("hi?", "all", chat_type="private"))


if __name__ == "__main__":
    unittest.main()
