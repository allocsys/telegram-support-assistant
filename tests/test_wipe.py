"""Delete data: file work (src/wipe.py), stored-copy removal (src/persist.py),
access wipe (src/access.py) and the buttons. Stdlib only."""
import base64
import json
import os
import tempfile
import unittest
import urllib.parse
from types import SimpleNamespace

from src.access import Access, AccessBackend
from src.analytics import log_name_matches
from src.buttons import admin_menu, delete_confirm, delete_menu, parse_callback
from src.persist import (
    DOCS_PREFIX,
    LOGS_PREFIX,
    MANIFEST_NAME,
    GithubStore,
    MultiStore,
    Persistence,
    StoreError,
    _dump_manifest,
)
from src.wipe import (
    CATEGORIES,
    CONFIRM_TEXT,
    WipeError,
    delete_log_files,
    is_category,
    reset_documents,
    snapshot_documents,
)


def write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class ListingStore:
    """A store that can list, with switches for failures."""

    label = "memory"

    def __init__(self):
        self.files = {}
        self.fail_put = False
        self.fail_list = False
        self.fail_delete = set()

    def get(self, name):
        return self.files.get(name)

    def put(self, name, data, message=""):
        if self.fail_put:
            raise StoreError("store down")
        self.files[name] = bytes(data)

    def delete(self, name):
        if name in self.fail_delete:
            raise StoreError("refused")
        self.files.pop(name, None)

    def list_names(self, prefix):
        if self.fail_list:
            raise StoreError("cannot list")
        return sorted(n for n in self.files if n.startswith(prefix))

    def close(self):
        pass


class TestLogNames(unittest.TestCase):
    def test_matches_monthly_files_of_that_base_only(self):
        self.assertTrue(log_name_matches("/data/questions.log", "questions-2026-11.log"))
        self.assertFalse(log_name_matches("/data/questions.log", "unanswered-2026-11.log"))
        self.assertFalse(log_name_matches("/data/questions.log", "questions-2026-11.log.bak"))
        self.assertFalse(log_name_matches("/data/questions.log", "questions.log"))
        self.assertFalse(log_name_matches("/data/questions.log", "my-questions-2026-11.log"))

    def test_categories_have_confirm_text(self):
        for cat in CATEGORIES:
            self.assertIn(cat, CONFIRM_TEXT)
        self.assertTrue(is_category("docs"))
        self.assertFalse(is_category("nope"))
        self.assertFalse(is_category(None))


class TestDocuments(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def files(self):
        out = {}
        for root, _, names in os.walk(self.dir):
            for n in names:
                p = os.path.join(root, n)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, self.dir)] = f.read()
        return out

    def test_snapshot_copies_the_documents(self):
        write(os.path.join(self.dir, "a.md"), b"# A\ntext")
        write(os.path.join(self.dir, "sub", "b.txt"), b"bee")
        write(os.path.join(self.dir, ".hidden.md"), b"no")
        self.assertEqual(snapshot_documents(self.dir), {"a.md": b"# A\ntext", os.path.join("sub", "b.txt"): b"bee"})

    def test_snapshot_over_the_limit_is_none(self):
        write(os.path.join(self.dir, "a.md"), b"x" * 100)
        self.assertIsNone(snapshot_documents(self.dir, max_bytes=10))

    def test_reset_removes_uploads_and_restores_deployed_documents(self):
        defaults = {"deployed.md": b"original", "gone.md": b"was deleted by an admin"}
        write(os.path.join(self.dir, "deployed.md"), b"replaced by an upload")
        write(os.path.join(self.dir, "upload.pdf"), b"uploaded")
        reset_documents(self.dir, defaults)
        self.assertEqual(self.files(), defaults)

    def test_reset_undo_puts_the_previous_documents_back(self):
        defaults = {"deployed.md": b"original", "gone.md": b"was deleted"}
        write(os.path.join(self.dir, "deployed.md"), b"replaced")
        write(os.path.join(self.dir, "upload.md"), b"uploaded")
        undo = reset_documents(self.dir, defaults)
        undo()
        self.assertEqual(self.files(), {"deployed.md": b"replaced", "upload.md": b"uploaded"})

    def test_reset_without_defaults_changes_nothing(self):
        write(os.path.join(self.dir, "upload.md"), b"uploaded")
        for defaults in ({}, None):
            with self.assertRaises(WipeError):
                reset_documents(self.dir, defaults)
        self.assertEqual(self.files(), {"upload.md": b"uploaded"})

    def test_reset_undoes_itself_when_writing_fails(self):
        write(os.path.join(self.dir, "upload.md"), b"uploaded")
        write(os.path.join(self.dir, "keep.md"), b"kept")
        # A default whose path is an existing directory cannot be written.
        os.makedirs(os.path.join(self.dir, "clash.md"))
        with self.assertRaises(OSError):
            reset_documents(self.dir, {"keep.md": b"deployed", "clash.md": b"x"})
        self.assertEqual(self.files()["upload.md"], b"uploaded")
        self.assertEqual(self.files()["keep.md"], b"kept")

    def test_delete_log_files_only_touches_monthly_logs(self):
        for name in ("questions-2026-10.log", "questions-2026-11.log", "feedback-2026-11.log", "notes.txt", "questions.log"):
            write(os.path.join(self.dir, name))
        removed = delete_log_files([os.path.join(self.dir, "questions.log"), os.path.join(self.dir, "feedback.log"), os.path.join(self.dir, "missing", "x.log"), ""])
        self.assertEqual(removed, 3)
        self.assertEqual(sorted(self.files()), ["notes.txt", "questions.log"])


class TestPersistenceWipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ListingStore()
        self.p = Persistence(self.store, self.tmp.name, flush_seconds=3600, timer_factory=lambda *a: SimpleNamespace(daemon=False, start=lambda: None, cancel=lambda: None))
        self.warnings = []

    def tearDown(self):
        self.tmp.cleanup()

    def seed_docs(self):
        self.store.files[MANIFEST_NAME] = _dump_manifest({"docs": ["a.md", "b.pdf"], "deleted": ["shipped.md"]})
        self.store.files[DOCS_PREFIX + "a.md"] = b"a"
        self.store.files[DOCS_PREFIX + "b.pdf"] = b"b"
        self.store.files[DOCS_PREFIX + "orphan.txt"] = b"left over from an old failure"
        self.store.files["settings.json"] = b"{}"

    def test_wipe_docs_clears_the_list_and_every_stored_copy(self):
        self.seed_docs()
        self.assertEqual(self.p.wipe_docs(), [])
        self.assertEqual(json.loads(self.store.files[MANIFEST_NAME])["docs"], [])
        self.assertEqual(json.loads(self.store.files[MANIFEST_NAME])["deleted"], [])
        self.assertEqual([n for n in self.store.files if n.startswith(DOCS_PREFIX)], [])
        self.assertIn("settings.json", self.store.files)  # other data is untouched

    def test_wipe_docs_fails_without_deleting_copies_when_the_list_cannot_be_cleared(self):
        self.seed_docs()
        self.store.fail_put = True
        with self.assertRaises(StoreError):
            self.p.wipe_docs()
        self.assertIn(DOCS_PREFIX + "a.md", self.store.files)
        self.assertEqual(json.loads(self.store.files[MANIFEST_NAME])["docs"], ["a.md", "b.pdf"])

    def test_wipe_docs_reports_copies_that_could_not_be_removed(self):
        self.seed_docs()
        self.store.fail_delete = {DOCS_PREFIX + "b.pdf"}
        failed = self.p.wipe_docs()
        self.assertEqual(len(failed), 1)
        self.assertIn("b.pdf", failed[0])
        self.assertNotIn(DOCS_PREFIX + "a.md", self.store.files)

    def test_wipe_docs_reports_a_listing_failure_but_still_removes_listed_copies(self):
        self.seed_docs()
        self.store.fail_list = True
        failed = self.p.wipe_docs()
        self.assertTrue(any("could not list" in f for f in failed))
        self.assertNotIn(DOCS_PREFIX + "a.md", self.store.files)

    def test_wipe_docs_refuses_to_overwrite_an_unreadable_list(self):
        self.store.files[MANIFEST_NAME] = b"{broken"
        with self.assertRaises(StoreError):
            self.p.wipe_docs()
        self.assertEqual(self.store.files[MANIFEST_NAME], b"{broken")

    def seed_logs(self):
        for name in ("questions-2026-10.log", "questions-2026-11.log", "feedback-2026-11.log", "other.log"):
            self.store.files[LOGS_PREFIX + name] = b"line\n"

    def test_wipe_logs_removes_stored_monthly_logs_of_the_given_bases(self):
        self.seed_logs()
        removed, failed = self.p.wipe_logs(["/d/questions.log", "/d/feedback.log"])
        self.assertEqual((removed, failed), (3, []))
        self.assertEqual([n for n in self.store.files if n.startswith(LOGS_PREFIX)], [LOGS_PREFIX + "other.log"])

    def test_wipe_logs_drops_unsaved_lines(self):
        path = os.path.join(self.tmp.name, "questions-2026-11.log")
        write(path, b"unsaved\n")
        self.p.mark_log(path)
        self.p.wipe_logs(["/d/questions.log"])
        self.p.flush()
        self.assertEqual(self.store.files, {})

    def test_wipe_logs_reports_copies_that_stay_and_a_listing_failure(self):
        self.seed_logs()
        self.store.fail_delete = {LOGS_PREFIX + "questions-2026-10.log"}
        removed, failed = self.p.wipe_logs(["/d/questions.log"])
        self.assertEqual(removed, 1)
        self.assertIn("questions-2026-10.log", failed[0])
        self.store.fail_list = True
        with self.assertRaises(StoreError):
            self.p.wipe_logs(["/d/questions.log"])


class FakeGithubDir:
    """Contents API with directory listings."""

    def __init__(self, files):
        self.files = dict(files)  # path -> bytes
        self.status = 200

    def __call__(self, method, url, headers, body=None):
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path.split("/contents/", 1)[1])
        if self.status != 200:
            return self.status, b"{}"
        if method == "GET" and path in self.files:
            return 200, json.dumps({"sha": "s", "content": base64.b64encode(self.files[path]).decode()}).encode()
        if method == "GET":
            prefix = path + "/"
            names = sorted({p[len(prefix):].split("/")[0] for p in self.files if p.startswith(prefix)})
            if not names:
                return 404, b"{}"
            return 200, json.dumps([{"name": n, "type": "file" if prefix + n in self.files else "dir"} for n in names]).encode()
        return 400, b"{}"


class TestStoreListing(unittest.TestCase):
    def test_github_lists_files_in_a_folder(self):
        fake = FakeGithubDir({"bot-data/docs-rag/logs/a.log": b"1", "bot-data/docs-rag/logs/b.log": b"2", "bot-data/docs-rag/logs/sub/c.log": b"3", "bot-data/docs-rag/other.json": b"{}"})
        store = GithubStore("o/r", "tok", request=fake)
        self.assertEqual(store.list_names(LOGS_PREFIX), ["logs/a.log", "logs/b.log"])

    def test_github_missing_folder_is_empty_and_errors_are_store_errors(self):
        fake = FakeGithubDir({})
        store = GithubStore("o/r", "tok", request=fake)
        self.assertEqual(store.list_names(LOGS_PREFIX), [])
        fake.status = 500
        with self.assertRaises(StoreError):
            store.list_names(LOGS_PREFIX)

    def test_multistore_lists_the_union_and_tolerates_one_failing_store(self):
        a, b = ListingStore(), ListingStore()
        a.files["logs/x.log"] = b"1"
        b.files["logs/y.log"] = b"2"
        multi = MultiStore([a, b])
        self.assertEqual(multi.list_names("logs/"), ["logs/x.log", "logs/y.log"])
        b.fail_list = True
        self.assertEqual(multi.list_names("logs/"), ["logs/x.log"])
        a.fail_list = True
        with self.assertRaises(StoreError):
            multi.list_names("logs/")

    def test_multistore_strict_delete_fails_when_any_store_fails(self):
        a, b = ListingStore(), ListingStore()
        a.files["x"] = b.files["x"] = b"1"
        b.fail_delete = {"x"}
        multi = MultiStore([a, b])
        with self.assertRaises(StoreError):
            multi.delete_all("x")
        self.assertNotIn("x", a.files)
        self.assertIn("x", b.files)
        multi.delete("x")  # the normal delete still tolerates one store being down

    def test_wipe_docs_through_a_multistore_reports_the_store_that_kept_a_copy(self):
        a, b = ListingStore(), ListingStore()
        for s in (a, b):
            s.files[MANIFEST_NAME] = _dump_manifest({"docs": ["a.md"], "deleted": []})
            s.files[DOCS_PREFIX + "a.md"] = b"a"
        b.fail_delete = {DOCS_PREFIX + "a.md"}
        with tempfile.TemporaryDirectory() as tmp:
            failed = Persistence(MultiStore([a, b]), tmp).wipe_docs()
        self.assertEqual(len(failed), 1)
        self.assertNotIn(DOCS_PREFIX + "a.md", a.files)


class MemoryAccessStore:
    def __init__(self, fail_put=False):
        self.rows = {}
        self.fail_put = fail_put

    def get(self, name):
        return self.rows.get(name)

    def put(self, name, data, message=""):
        if self.fail_put:
            raise RuntimeError("db down")
        self.rows[name] = data


def access_config():
    return SimpleNamespace(access_gate=True, admin_passphrase="", admin_ids={7})


class TestAccessWipe(unittest.TestCase):
    def build(self, store=None):
        config = access_config()
        access = Access(config, AccessBackend(store) if store is not None else None)
        access.load()
        return config, access

    def fill(self, access):
        access.set_passphrase("correct horse")
        access.create_invite("admin")
        result = access.attempt(42, "Ann", "correct horse")
        self.assertTrue(result["ok"])
        invite = access.create_invite("admin")
        access.attempt(43, "Bob", invite["code"])

    def test_wipe_clears_grants_invites_passphrase_and_admin_roles(self):
        store = MemoryAccessStore()
        config, access = self.build(store)
        self.fill(access)
        self.assertIn(43, config.admin_ids)
        access.arm(7)
        access.wipe()
        self.assertEqual(access.list_users(), [])
        self.assertEqual(access.list_invites(), [])
        self.assertEqual(access.passphrase_source(), "none")
        self.assertFalse(access.is_granted(42))
        self.assertFalse(access.is_armed(7))
        self.assertEqual(config.admin_ids, {7})  # owners stay, the admin invite is gone
        saved = json.loads(store.rows["access.json"])
        self.assertEqual((saved["passphrase"], saved["users"], saved["invites"]), (None, [], []))

    def test_wipe_keeps_the_environment_passphrase(self):
        config = access_config()
        config.admin_passphrase = "from the env"
        access = Access(config)
        access.wipe()
        self.assertEqual(access.passphrase_source(), "env")

    def test_wipe_changes_nothing_when_the_store_refuses(self):
        store = MemoryAccessStore()
        config, access = self.build(store)
        self.fill(access)
        store.fail_put = True
        with self.assertRaises(RuntimeError):
            access.wipe()
        self.assertTrue(access.is_granted(42))
        self.assertEqual(access.passphrase_source(), "saved")
        self.assertIn(43, config.admin_ids)


class TestDeleteButtons(unittest.TestCase):
    def test_admin_menu_shows_delete_data_to_owners_only(self):
        flat = lambda rows: [d for row in rows for _, d in row]  # noqa: E731
        self.assertNotIn("del:home", flat(admin_menu()))
        self.assertIn("del:home", flat(admin_menu(owner=True)))
        self.assertEqual(flat(admin_menu(owner=True))[-1], "menu:home")

    def test_menus_and_parsing_round_trip(self):
        flat = lambda rows: [d for row in rows for _, d in row]  # noqa: E731
        self.assertEqual(flat(delete_menu()), [f"del:cat:{c}" for c in CATEGORIES] + ["menu:admin"])
        self.assertEqual(flat(delete_confirm("logs")), ["del:ok:logs", "del:home"])
        self.assertEqual(parse_callback("del:home"), {"type": "delete", "action": "home"})
        self.assertEqual(parse_callback("del:cat:all"), {"type": "delete", "action": "cat", "cat": "all"})
        self.assertEqual(parse_callback("del:ok:docs"), {"type": "delete", "action": "ok", "cat": "docs"})

    def test_garbled_delete_data_is_ignored(self):
        for data in ("del:ok:bogus", "del:cat:", "del:ok:", "del:", "del:cat:docs:x", "del:cancel"):
            self.assertIsNone(parse_callback(data), data)


if __name__ == "__main__":
    unittest.main()
