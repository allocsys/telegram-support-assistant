import asyncio
import re
import unittest

from src.bot_menu import (
    ADMIN_COMMANDS,
    DESCRIPTION,
    PUBLIC_COMMANDS,
    SHORT_DESCRIPTION,
    setup_bot_menu,
)


class FakeBot:
    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)

    async def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name in self.fail_on:
            raise RuntimeError("boom")
        return True

    async def set_my_commands(self, commands, scope=None):
        return await self._record("set_my_commands", commands, scope=scope)

    async def delete_my_commands(self, scope=None):
        return await self._record("delete_my_commands", scope=scope)

    async def set_my_description(self, description):
        return await self._record("set_my_description", description)

    async def set_my_short_description(self, short_description):
        return await self._record("set_my_short_description", short_description)


def scope(uid):
    return ("chat", uid)


class BotMenuTest(unittest.TestCase):
    def test_sets_commands_and_descriptions(self):
        bot = FakeBot()
        failed = asyncio.run(setup_bot_menu(bot, set(), scope_for=scope))
        self.assertEqual(failed, [])
        self.assertEqual(
            [c[0] for c in bot.calls],
            ["set_my_commands", "set_my_description", "set_my_short_description"],
        )
        self.assertEqual(bot.calls[0][1][0], PUBLIC_COMMANDS)
        self.assertIsNone(bot.calls[0][2]["scope"])
        self.assertEqual(bot.calls[1][1][0], DESCRIPTION)
        self.assertEqual(bot.calls[2][1][0], SHORT_DESCRIPTION)

    def test_admin_commands_are_not_listed(self):
        self.assertEqual(ADMIN_COMMANDS, [])
        self.assertEqual([name for name, _ in PUBLIC_COMMANDS], ["start", "menu", "help"])

    def test_admins_get_old_per_chat_list_cleared(self):
        bot = FakeBot()
        asyncio.run(setup_bot_menu(bot, {222, 111}, scope_for=scope))
        cleared = [c for c in bot.calls if c[0] == "delete_my_commands"]
        self.assertEqual([c[2]["scope"] for c in cleared], [("chat", 111), ("chat", 222)])
        self.assertFalse([c for c in bot.calls if c[0] == "set_my_commands" and c[2]["scope"]])

    def test_failure_is_logged_and_rest_still_runs(self):
        bot = FakeBot(fail_on={"set_my_description"})
        with self.assertLogs("faq-bot", level="WARNING") as logs:
            failed = asyncio.run(setup_bot_menu(bot, set(), scope_for=scope))
        self.assertEqual(failed, ["description"])
        self.assertEqual(len(bot.calls), 3)
        self.assertIn("description failed: boom", logs.output[0])

    def test_texts_fit_telegram_limits(self):
        self.assertLessEqual(len(DESCRIPTION), 512)
        self.assertLessEqual(len(SHORT_DESCRIPTION), 120)
        for command, description in PUBLIC_COMMANDS + ADMIN_COMMANDS:
            self.assertRegex(command, re.compile(r"^[a-z0-9_]{1,32}$"))
            self.assertTrue(1 <= len(description) <= 256)


if __name__ == "__main__":
    unittest.main()
