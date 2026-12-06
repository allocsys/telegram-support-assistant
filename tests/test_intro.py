"""Client-editable bot intro: BOT_DESCRIPTION / BOT_SHORT_DESCRIPTION."""
import asyncio
import unittest

from src.bot_menu import DESCRIPTION, SHORT_DESCRIPTION, setup_bot_menu
from src.config import load_config
from tests.test_bot_menu import FakeBot, scope

BASE = {"BOT_TOKEN": "x"}


def sent(bot, name):
    return next(c for c in bot.calls if c[0] == name)[1][0]


class IntroTest(unittest.TestCase):
    def test_empty_by_default(self):
        cfg = load_config(dict(BASE))
        self.assertEqual(cfg.bot_description, "")
        self.assertEqual(cfg.bot_short_description, "")

    def test_backslash_n_becomes_new_line(self):
        cfg = load_config({**BASE, "BOT_DESCRIPTION": "  Hello!\\n\\nPress Start.  ", "BOT_SHORT_DESCRIPTION": " Short "})
        self.assertEqual(cfg.bot_description, "Hello!\n\nPress Start.")
        self.assertEqual(cfg.bot_short_description, "Short")

    def test_custom_intro_sent_and_empty_uses_default(self):
        bot = FakeBot()
        asyncio.run(setup_bot_menu(bot, set(), scope_for=scope, description="Custom", short_description="Short one"))
        self.assertEqual(sent(bot, "set_my_description"), "Custom")
        self.assertEqual(sent(bot, "set_my_short_description"), "Short one")
        cfg = load_config(dict(BASE))
        bot = FakeBot()
        asyncio.run(
            setup_bot_menu(
                bot, set(), scope_for=scope,
                description=cfg.bot_description, short_description=cfg.bot_short_description,
            )
        )
        self.assertEqual(sent(bot, "set_my_description"), DESCRIPTION)
        self.assertEqual(sent(bot, "set_my_short_description"), SHORT_DESCRIPTION)

    def test_too_long_is_cut_with_warning(self):
        bot = FakeBot()
        with self.assertLogs("faq-bot", level="WARNING") as logs:
            asyncio.run(setup_bot_menu(bot, set(), scope_for=scope, description="a" * 600, short_description="b" * 150))
        self.assertEqual(len(sent(bot, "set_my_description")), 512)
        self.assertEqual(len(sent(bot, "set_my_short_description")), 120)
        self.assertIn("BOT_DESCRIPTION is 600 chars", logs.output[0])
        self.assertIn("BOT_SHORT_DESCRIPTION is 150 chars", logs.output[1])


if __name__ == "__main__":
    unittest.main()
