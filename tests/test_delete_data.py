"""Delete data screens and wipes through the real handler (owner only, private
chat, confirmation). Skipped when python-telegram-bot isn't installed."""
import os
import tempfile
import unittest
from unittest import mock

try:
    import telegram  # noqa: F401

    TELEGRAM = True
except ImportError:
    TELEGRAM = False

if TELEGRAM:
    import main as bot_main
    from src.access import Access, is_owner
    from src.config import load_config
    from src.persist import DOCS_PREFIX, LOGS_PREFIX, MANIFEST_NAME, SETTINGS_NAME, Persistence, _dump_manifest
    from src.rag import FAQBot
    from src.wipe import snapshot_documents
    from tests.test_callbacks import FakeCallbackUpdate, keyboard_data
    from tests.test_main import FakeContext
    from tests.test_wipe import ListingStore

OWNER = 123
ORIGINAL = "## What are your opening hours?\nWe are open from 9am to 6pm, Monday to Friday.\n"


@unittest.skipUnless(TELEGRAM, "python-telegram-bot not installed")
class TestDeleteData(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._proxy_patch = mock.patch.dict(os.environ, {"no_proxy": "localhost,127.0.0.1", "NO_PROXY": "localhost,127.0.0.1"})
        self._proxy_patch.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.docs = os.path.join(self.dir, "docs")
        os.makedirs(self.docs)
        with open(os.path.join(self.docs, "faq.md"), "w", encoding="utf-8") as f:
            f.write(ORIGINAL)
        self.config = load_config({
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.docs,
            "ADMIN_IDS": str(OWNER),
            "GROUP_MODE": "questions",
            "QUESTIONS_LOG": os.path.join(self.dir, "logs", "questions.log"),
            "UNANSWERED_LOG": os.path.join(self.dir, "logs", "unanswered.log"),
            "FEEDBACK_LOG": os.path.join(self.dir, "logs", "feedback.log"),
        })
        is_owner(self.config, OWNER)  # remember the owners before an admin grant is added
        self.default_docs = snapshot_documents(self.docs)
        self.faq_bot = FAQBot(self.config)
        self.access = Access(self.config)
        self.app = bot_main.create_application(self.config, self.faq_bot, access=self.access)
        self.app.bot_data["rate_limiter"].cooldown = 0
        self.store = ListingStore()
        self.persistence = Persistence(self.store, self.docs, flush_seconds=3600)
        self.app.bot_data["persistence"] = self.persistence
        self.app.bot_data["default_docs"] = self.default_docs
        self.app.bot_data["default_group_mode"] = "questions"

    def tearDown(self):
        self.tmp.cleanup()
        self._proxy_patch.stop()

    async def tap(self, data, user_id=OWNER, chat_type="private"):
        upd = FakeCallbackUpdate(data, user_id=user_id)
        upd.message.chat.type = chat_type
        await bot_main.on_callback(upd, FakeContext(self.app))
        return upd

    async def confirm(self, cat, user_id=OWNER):
        await self.tap(f"del:cat:{cat}", user_id=user_id)
        return await self.tap(f"del:ok:{cat}", user_id=user_id)

    def result_text(self, upd):
        return upd.callback_query.edits[-1][0]

    def write_doc(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def doc_names(self):
        return sorted(n for n in os.listdir(self.docs) if n.endswith(".md"))

    # -- who can use it ---------------------------------------------------
    async def test_only_owners_in_a_private_chat(self):
        self.config.admin_ids.add(999)  # an admin by invite: not an owner
        for user in (1, 999):
            for data in ("del:home", "del:cat:all", "del:ok:all"):
                upd = await self.tap(data, user_id=user)
                self.assertEqual(upd.callback_query.edits, [], (user, data))
                self.assertEqual(upd.callback_query.acks[0], ("Owner only.", True))
        upd = await self.tap("del:home", chat_type="supergroup")
        self.assertEqual(upd.callback_query.edits, [])
        self.assertIn("private chat", upd.callback_query.acks[0][0])

    async def test_admin_menu_shows_delete_data_to_owners_only(self):
        owner = await self.tap("menu:admin")
        self.assertIn("del:home", keyboard_data(owner.callback_query.edits[0][1]))
        self.config.admin_ids.add(999)
        admin = await self.tap("menu:admin", user_id=999)
        self.assertNotIn("del:home", keyboard_data(admin.callback_query.edits[0][1]))

    # -- confirmation -----------------------------------------------------
    async def test_screens_and_confirmation_flow(self):
        home = await self.tap("del:home")
        self.assertEqual(keyboard_data(home.callback_query.edits[0][1])[-1], "menu:admin")
        confirm = await self.tap("del:cat:logs")
        self.assertIn("Delete the question logs?", confirm.callback_query.edits[0][0])
        self.assertEqual(keyboard_data(confirm.callback_query.edits[0][1]), ["del:ok:logs", "del:home"])

    async def test_a_tap_without_asking_first_does_nothing(self):
        self.write_doc("upload.md", "## Q\nA.\n")
        upd = await self.tap("del:ok:docs")
        self.assertEqual(upd.callback_query.edits, [])
        self.assertIn("expired", upd.callback_query.acks[0][0])
        self.assertIn("upload.md", self.doc_names())

    async def test_confirmation_is_for_one_category_and_one_use(self):
        self.write_doc("upload.md", "## Q\nA.\n")
        await self.tap("del:cat:logs")
        upd = await self.tap("del:ok:docs")  # asked about logs, not documents
        self.assertEqual(upd.callback_query.edits, [])
        self.assertIn("upload.md", self.doc_names())
        await self.tap("del:cat:docs")
        first = await self.tap("del:ok:docs")
        self.assertIn("Deletion results", self.result_text(first))
        self.write_doc("again.md", "## Q2\nA2.\n")
        second = await self.tap("del:ok:docs")  # the confirmation was used up
        self.assertEqual(second.callback_query.edits, [])
        self.assertIn("again.md", self.doc_names())

    async def test_confirmation_expires(self):
        self.write_doc("upload.md", "## Q\nA.\n")
        await self.tap("del:cat:docs")
        with mock.patch.object(bot_main.time, "monotonic", return_value=10**9):
            upd = await self.tap("del:ok:docs")
        self.assertEqual(upd.callback_query.edits, [])
        self.assertIn("upload.md", self.doc_names())

    async def test_cancel_forgets_the_pending_confirmation(self):
        self.write_doc("upload.md", "## Q\nA.\n")
        await self.tap("del:cat:docs")
        await self.tap("del:home")  # Cancel
        upd = await self.tap("del:ok:docs")
        self.assertEqual(upd.callback_query.edits, [])
        self.assertIn("upload.md", self.doc_names())

    # -- documents --------------------------------------------------------
    async def test_documents_go_back_to_the_deployed_ones(self):
        self.write_doc("faq.md", "## Replaced\nBy an admin upload.\n")
        self.write_doc("upload.md", "## Uploaded question\nUploaded answer.\n")
        self.store.files[MANIFEST_NAME] = _dump_manifest({"docs": ["faq.md", "upload.md"], "deleted": ["old.md"]})
        self.store.files[DOCS_PREFIX + "upload.md"] = b"stored copy"
        self.faq_bot.reload()
        self.assertIn("Uploaded question", self.faq_bot.question_list(10))
        upd = await self.confirm("docs")
        text = self.result_text(upd)
        self.assertIn("uploaded documents: back to the deployed documents", text)
        self.assertEqual(self.doc_names(), ["faq.md"])
        with open(os.path.join(self.docs, "faq.md"), encoding="utf-8") as f:
            self.assertEqual(f.read(), ORIGINAL)
        self.assertEqual(self.faq_bot.question_list(10), ["What are your opening hours?"])
        self.assertNotIn(DOCS_PREFIX + "upload.md", self.store.files)
        self.assertIn(b'"docs": []', self.store.files[MANIFEST_NAME])
        self.assertEqual(keyboard_data(upd.callback_query.edits[-1][1]), ["menu:admin"])

    async def test_failed_reload_changes_nothing(self):
        self.write_doc("upload.md", "## Uploaded question\nUploaded answer.\n")
        self.faq_bot.reload()
        real = self.faq_bot.reload
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("index broke")
            return real()

        with mock.patch.object(self.faq_bot, "reload", side_effect=flaky):
            upd = await self.confirm("docs")
        self.assertIn("failed (nothing changed (index broke))", self.result_text(upd))
        self.assertEqual(self.doc_names(), ["faq.md", "upload.md"])
        self.assertIn("Uploaded question", self.faq_bot.question_list(10))

    async def test_no_deployed_documents_is_reported_and_nothing_is_deleted(self):
        self.app.bot_data["default_docs"] = {}
        self.write_doc("upload.md", "## Q\nA.\n")
        upd = await self.confirm("docs")
        self.assertIn("failed (no documents came with the deployment", self.result_text(upd))
        self.assertIn("upload.md", self.doc_names())

    async def test_stored_list_that_cannot_be_cleared_is_not_reported_as_success(self):
        self.write_doc("upload.md", "## Q\nA.\n")
        self.store.fail_put = True
        upd = await self.confirm("docs")
        text = self.result_text(upd)
        self.assertIn("stored document list was NOT cleared", text)
        self.assertEqual(self.doc_names(), ["faq.md"])

    async def test_documents_without_storage(self):
        self.app.bot_data["persistence"] = None
        self.write_doc("upload.md", "## Q\nA.\n")
        upd = await self.confirm("docs")
        self.assertIn("back to the deployed documents", self.result_text(upd))
        self.assertEqual(self.doc_names(), ["faq.md"])

    # -- logs -------------------------------------------------------------
    async def test_logs_are_deleted_on_disk_and_in_storage(self):
        logs = os.path.join(self.dir, "logs")
        os.makedirs(logs)
        for name in ("questions-2026-10.log", "questions-2026-11.log", "unanswered-2026-11.log", "keep.txt"):
            with open(os.path.join(logs, name), "w", encoding="utf-8") as f:
                f.write("{}\n")
        for name in ("questions-2026-09.log", "feedback-2026-11.log", "other.log"):
            self.store.files[LOGS_PREFIX + name] = b"{}\n"
        upd = await self.confirm("logs")
        self.assertIn("question logs: deleted (3 on disk, 2 in storage)", self.result_text(upd))
        self.assertEqual(os.listdir(logs), ["keep.txt"])
        self.assertEqual([n for n in self.store.files if n.startswith(LOGS_PREFIX)], [LOGS_PREFIX + "other.log"])

    async def test_logs_that_stay_in_storage_are_reported(self):
        self.store.files[LOGS_PREFIX + "questions-2026-09.log"] = b"{}\n"
        self.store.fail_delete = {LOGS_PREFIX + "questions-2026-09.log"}
        upd = await self.confirm("logs")
        self.assertIn("question logs: failed (deleted 0 on disk and 0 stored, but these stored copies remain", self.result_text(upd))

    async def test_logs_without_storage(self):
        self.app.bot_data["persistence"] = None
        upd = await self.confirm("logs")
        self.assertIn("question logs: deleted (0 on disk)", self.result_text(upd))

    # -- settings ---------------------------------------------------------
    async def test_settings_go_back_to_default(self):
        self.config.group_mode = "all"
        self.store.files[SETTINGS_NAME] = b'{"version": 1, "settings": {"group_mode": "all"}}'
        upd = await self.confirm("settings")
        self.assertIn("saved settings: reset to default", self.result_text(upd))
        self.assertEqual(self.config.group_mode, "questions")
        self.assertNotIn("group_mode", self.store.files[SETTINGS_NAME].decode())

    async def test_settings_stored_value_that_stays_is_reported(self):
        self.config.group_mode = "all"
        self.store.fail_put = True
        self.store.files[SETTINGS_NAME] = b'{"version": 1, "settings": {"group_mode": "all"}}'
        upd = await self.confirm("settings")
        self.assertIn("the stored setting was not cleared", self.result_text(upd))

    # -- access -----------------------------------------------------------
    async def test_access_list_is_cleared(self):
        self.access.set_passphrase("correct horse")
        self.access.attempt(42, "Ann", "correct horse")
        upd = await self.confirm("access")
        self.assertIn("access list: granted people, invite codes and the saved passphrase cleared", self.result_text(upd))
        self.assertFalse(self.access.is_granted(42))
        self.assertEqual(self.access.passphrase_source(), "none")

    async def test_access_not_available(self):
        self.app.bot_data["access"] = None
        upd = await self.confirm("access")
        self.assertIn("access list: failed (access control is not available)", self.result_text(upd))

    # -- everything -------------------------------------------------------
    async def test_everything_reports_each_category_and_continues_after_a_failure(self):
        self.app.bot_data["default_docs"] = {}  # documents cannot be restored
        self.write_doc("upload.md", "## Q\nA.\n")
        self.config.group_mode = "all"
        self.access.set_passphrase("correct horse")
        upd = await self.confirm("all")
        text = self.result_text(upd)
        self.assertIn("uploaded documents: failed", text)
        self.assertIn("question logs: deleted", text)
        self.assertIn("saved settings: reset to default", text)
        self.assertIn("access list: granted people", text)
        self.assertEqual(self.config.group_mode, "questions")
        self.assertEqual(self.access.passphrase_source(), "none")
        self.assertIn("upload.md", self.doc_names())


if __name__ == "__main__":
    unittest.main()
