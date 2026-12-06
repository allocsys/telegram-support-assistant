"""The owner 🔑 Access screen: menu entry, callback data, owner-only taps, codes, people, passphrase.
Skipped when python-telegram-bot isn't installed."""
import os
import re
import tempfile
import unittest
from unittest import mock

try:
    import telegram  # noqa: F401

    TELEGRAM = True
except ImportError:
    TELEGRAM = False

from src.buttons import main_menu, parse_callback

if TELEGRAM:
    import main as bot_main
    from src.access import Access
    from src.config import load_config
    from src.rag import FAQBot
    from tests.test_callbacks import FakeCallbackUpdate, keyboard_data
    from tests.test_main import FakeContext

OWNER = 123
ADMIN_BY_CODE = 99


class FailingBackend:
    def load(self):
        return None

    def save(self, data):
        raise RuntimeError("db down")


class TestAccessCallbackData(unittest.TestCase):
    def test_access_callbacks_parse(self):
        self.assertEqual(parse_callback("acc:home"), {"type": "access", "action": "home"})
        self.assertEqual(parse_callback("acc:new:admin"), {"type": "access", "action": "new", "role": "admin"})
        self.assertEqual(parse_callback("acc:rinv:0a1b2c3d"), {"type": "access", "action": "rinv", "id": "0a1b2c3d"})
        self.assertEqual(parse_callback("acc:rusr:5470224316"), {"type": "access", "action": "rusr", "id": "5470224316"})
        self.assertIsNone(parse_callback("acc:rinv:nothex!!"))
        self.assertIsNone(parse_callback("acc:new:owner"))

    def test_access_entry_is_for_owners_only(self):
        flat = lambda rows: [d for row in rows for _, d in row]  # noqa: E731
        self.assertIn("acc:home", flat(main_menu(owner=True)))
        self.assertNotIn("acc:home", flat(main_menu(admin=True)))


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestAccessScreen(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy_patch = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy_patch.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(os.path.join(self.dir, "faq.md"), "w", encoding="utf-8") as f:
            f.write("## How do I book?\nSend /book in this chat and pick a time.\n")
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.dir,
            "ADMIN_IDS": str(OWNER),
            "QUESTIONS_LOG": os.path.join(self.dir, "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "feedback.log"),
        })
        self.faq_bot = FAQBot(self.config)
        self.build()

    def build(self, backend=None, gate=True):
        self.config.access_gate = gate
        self.access = Access(self.config, backend)
        self.app = bot_main.create_application(self.config, self.faq_bot, self.access)
        self.app.bot_data["rate_limiter"].cooldown = 0

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    async def tap(self, data, user_id=OWNER, chat_type="private"):
        upd = FakeCallbackUpdate(data, user_id=user_id)
        upd.message.chat.type = chat_type
        await bot_main.on_callback(upd, FakeContext(self.app))
        return upd

    def shown(self, upd):
        return upd.callback_query.edits[-1]

    async def test_home_menu_has_access_for_the_owner_only(self):
        self.config.admin_ids.add(ADMIN_BY_CODE)  # an admin-code person: admin, not owner
        owner = await self.tap("menu:home", user_id=OWNER)
        admin = await self.tap("menu:home", user_id=ADMIN_BY_CODE)
        self.assertIn("acc:home", keyboard_data(self.shown(owner)[1]))
        self.assertNotIn("acc:home", keyboard_data(self.shown(admin)[1]))

    async def test_non_owners_cannot_use_access_even_admins(self):
        self.config.admin_ids.add(ADMIN_BY_CODE)
        for data in ("acc:home", "acc:new:admin", "acc:pass"):
            upd = await self.tap(data, user_id=ADMIN_BY_CODE)
            self.assertEqual(upd.callback_query.acks, [("Owner only.", False)])
            self.assertEqual(upd.callback_query.edits, [])
        self.assertEqual(self.access.list_invites(), [])
        self.assertFalse(self.access.is_armed(ADMIN_BY_CODE))

    async def test_access_needs_a_private_chat(self):
        upd = await self.tap("acc:new:user", chat_type="group")
        self.assertIn("private chat", upd.callback_query.acks[0][0])
        self.assertTrue(upd.callback_query.acks[0][1])
        self.assertEqual(upd.callback_query.edits, [])
        self.assertEqual(self.access.list_invites(), [])

    async def test_home_shows_gate_counts_and_buttons(self):
        upd = await self.tap("acc:home")
        text, markup = self.shown(upd)
        self.assertIn("Gate: on, passphrase: none", text)
        self.assertIn("People: 0. Open codes: 0.", text)
        self.assertEqual(
            keyboard_data(markup),
            ["acc:new:user", "acc:new:admin", "acc:invites", "acc:people", "acc:pass", "menu:home"],
        )

    async def test_new_admin_code_is_shown_once_and_redeems_with_the_right_role(self):
        upd = await self.tap("acc:new:admin")
        text = self.shown(upd)[0]
        self.assertIn("New admin code", text)
        code = re.search(r"[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}", text).group(0)
        self.assertEqual(len(self.access.list_invites()), 1)
        result = self.access.attempt(42, "Ann", code)
        self.assertTrue(result["ok"])
        self.assertEqual(result["role"], "admin")
        self.assertIn(42, self.config.admin_ids)
        self.assertNotIn(42, self.config.owner_ids)

    async def test_codes_list_and_revoke(self):
        a = self.access.create_invite("user")
        self.access.create_invite("admin")
        listing = await self.tap("acc:invites")
        self.assertIn(f"acc:rinv:{a['id']}", keyboard_data(self.shown(listing)[1]))
        revoked = await self.tap(f"acc:rinv:{a['id']}")
        self.assertIn(f"Code {a['id']} revoked", self.shown(revoked)[0])
        self.assertEqual(len(self.access.list_invites()), 1)
        again = await self.tap(f"acc:rinv:{a['id']}")
        self.assertIn("already used, expired or revoked", self.shown(again)[0])

    async def test_empty_lists_say_so_and_offer_back(self):
        invites = await self.tap("acc:invites")
        people = await self.tap("acc:people")
        self.assertIn("No unused invite codes", self.shown(invites)[0])
        self.assertIn("No one has been granted access", self.shown(people)[0])
        self.assertEqual(keyboard_data(self.shown(invites)[1]), ["acc:home"])

    async def test_people_list_shows_roles_and_revoke_ends_admin_rights(self):
        self.access.attempt(42, "Ann", self.access.create_invite("admin")["code"])
        self.access.attempt(43, "Bob", self.access.create_invite("user")["code"])
        listing = await self.tap("acc:people")
        labels = [b.text for row in self.shown(listing)[1].inline_keyboard for b in row]
        self.assertTrue(any("Ann · admin" in t for t in labels))
        self.assertTrue(any("Bob · user" in t for t in labels))
        revoked = await self.tap("acc:rusr:42")
        self.assertIn("Access revoked for 42", self.shown(revoked)[0])
        self.assertFalse(self.access.is_granted(42))
        self.assertNotIn(42, self.config.admin_ids)
        self.assertTrue(self.access.is_granted(43))

    async def test_set_passphrase_arms_the_owner_and_any_other_tap_cancels(self):
        upd = await self.tap("acc:pass")
        self.assertTrue(self.access.is_armed(OWNER))
        self.assertIn("Send the new passphrase", self.shown(upd)[0])
        await self.tap("acc:home")
        self.assertFalse(self.access.is_armed(OWNER))

    async def test_codes_explain_themselves_when_the_gate_is_off(self):
        self.build(gate=False)
        upd = await self.tap("acc:new:user")
        self.assertIn("gate is off", self.shown(upd)[0])
        self.assertEqual(self.access.list_invites(), [])

    async def test_a_failing_save_shows_an_error_and_keeps_the_screen_usable(self):
        self.build(backend=FailingBackend())
        upd = await self.tap("acc:new:user")
        text, markup = self.shown(upd)
        self.assertIn("Could not create the code: db down", text)
        self.assertEqual(keyboard_data(markup), ["acc:home"])
        self.assertEqual(self.access.list_invites(), [])

    async def test_no_access_object_means_owner_only_popup(self):
        app = bot_main.create_application(self.config, self.faq_bot, None)
        upd = FakeCallbackUpdate("acc:home", user_id=OWNER)
        await bot_main.on_callback(upd, FakeContext(app))
        self.assertEqual(upd.callback_query.acks, [("Owner only.", False)])


if __name__ == "__main__":
    unittest.main()
