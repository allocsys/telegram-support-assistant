"""Tests for src/persist.py (stdlib only: fake stores, fake Postgres, fake GitHub)."""
import json
import os
import tempfile
import unittest
import urllib.parse

from src import analytics
from src.config import load_config
from src.persist import (
    DOCS_PREFIX,
    LOGS_PREFIX,
    MANIFEST_NAME,
    GithubStore,
    MultiStore,
    Persistence,
    PostgresStore,
    StoreError,
    _valid_rel,
    build_persistence,
)


class MemoryStore:
    label = "memory"

    def __init__(self):
        self.files = {}
        self.fail_get = False
        self.fail_put = False
        self.fail_delete = False
        self.puts = []

    def get(self, name):
        if self.fail_get:
            raise StoreError("store down")
        return self.files.get(name)

    def put(self, name, data, message=""):
        if self.fail_put:
            raise StoreError("store down")
        self.files[name] = bytes(data)
        self.puts.append(name)

    def delete(self, name):
        if self.fail_delete:
            raise StoreError("store down")
        self.files.pop(name, None)

    def close(self):
        pass


class FakeTimer:
    instances = []

    def __init__(self, interval, fn):
        self.interval, self.fn, self.daemon, self.started, self.cancelled = interval, fn, False, False, False
        FakeTimer.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


class ValidRelTests(unittest.TestCase):
    def test_accepts_plain_and_nested_names(self):
        self.assertTrue(_valid_rel("guide.pdf"))
        self.assertTrue(_valid_rel("sub/Guide v2.docx"))

    def test_rejects_unsafe_or_unsupported(self):
        for bad in ("", "../x.pdf", "/etc/x.pdf", "a/../x.pdf", ".hidden.pdf", "~$lock.docx", "a\\b.pdf", "x.exe", "x.example.md", None, 5):
            self.assertFalse(_valid_rel(bad), bad)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.docs = os.path.join(self._tmp.name, "docs")
        os.makedirs(self.docs)
        self.logs = os.path.join(self._tmp.name, "logs")
        os.makedirs(self.logs)
        self.store = MemoryStore()
        self.warnings = []
        FakeTimer.instances = []
        self.log_file = os.path.join(self.logs, "questions-2026-12.log")
        self.p = self.make()

    def make(self, store=None):
        return Persistence(
            store or self.store,
            self.docs,
            log_files=lambda: [self.log_file],
            flush_seconds=60,
            timer_factory=FakeTimer,
            warn=self.warnings.append,
        )

    def write_doc(self, name, data=b"hello"):
        path = os.path.join(self.docs, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    def manifest(self):
        return json.loads(self.store.files[MANIFEST_NAME])

    # -- documents --

    def test_save_doc_stores_file_and_manifest(self):
        self.write_doc("guide.md", b"# Guide\ntext")
        self.p.save_doc("guide.md")
        self.assertEqual(self.store.files[DOCS_PREFIX + "guide.md"], b"# Guide\ntext")
        self.assertEqual(self.manifest()["docs"], ["guide.md"])

    def test_restore_writes_documents_on_a_fresh_disk(self):
        self.write_doc("guide.md", b"# Guide\ntext")
        self.p.save_doc("guide.md")
        os.unlink(os.path.join(self.docs, "guide.md"))  # redeploy wipes the disk
        summary = self.make().restore()
        self.assertEqual(summary["docs"], 1)
        with open(os.path.join(self.docs, "guide.md"), "rb") as f:
            self.assertEqual(f.read(), b"# Guide\ntext")
        self.assertEqual([n for n in os.listdir(self.docs) if n.startswith(".")], [])  # no temp files left

    def test_replacing_a_document_overwrites_the_stored_copy(self):
        self.write_doc("a.md", b"one")
        self.p.save_doc("a.md")
        self.write_doc("a.md", b"two")
        self.p.save_doc("a.md")
        self.assertEqual(self.store.files[DOCS_PREFIX + "a.md"], b"two")
        self.assertEqual(self.manifest()["docs"], ["a.md"])

    def test_delete_doc_removes_stored_copy_and_records_tombstone(self):
        self.write_doc("a.md")
        self.write_doc("b.md")
        self.p.save_doc("a.md")
        self.p.delete_doc("a.md")
        self.assertNotIn(DOCS_PREFIX + "a.md", self.store.files)
        self.assertEqual(self.manifest(), {"version": 1, "docs": [], "deleted": ["a.md"]})

    def test_deleted_document_that_ships_with_the_repo_stays_deleted(self):
        self.write_doc("demo.md")  # baked into the deploy
        self.write_doc("other.md")
        self.p.delete_doc("demo.md")
        os.unlink(os.path.join(self.docs, "demo.md"))
        self.write_doc("demo.md")  # next deploy ships it again
        summary = self.make().restore()
        self.assertEqual(summary["removed"], 1)
        self.assertFalse(os.path.exists(os.path.join(self.docs, "demo.md")))

    def test_tombstone_never_removes_the_last_document(self):
        self.write_doc("demo.md")
        self.p.delete_doc("demo.md")
        self.make().restore()
        self.assertTrue(os.path.exists(os.path.join(self.docs, "demo.md")))

    def test_uploading_again_clears_the_tombstone(self):
        self.write_doc("a.md")
        self.p.delete_doc("a.md")
        self.p.save_doc("a.md")
        self.assertEqual(self.manifest()["deleted"], [])
        self.assertEqual(self.manifest()["docs"], ["a.md"])

    def test_failed_save_raises_and_keeps_manifest_unchanged(self):
        self.write_doc("a.md")
        self.store.fail_put = True
        with self.assertRaises(StoreError):
            self.p.save_doc("a.md")
        self.store.fail_put = False
        self.p.save_doc("a.md")  # works again once the store is back
        self.assertEqual(self.manifest()["docs"], ["a.md"])

    def test_unreadable_manifest_blocks_writes_instead_of_erasing_it(self):
        self.write_doc("a.md")
        self.write_doc("b.md")
        self.p.save_doc("a.md")
        stored = self.store.files[MANIFEST_NAME]
        fresh = self.make()  # new process; store is down at start-up
        self.store.fail_get = True
        fresh.restore()
        self.assertTrue(any("document list" in w for w in self.warnings))
        with self.assertRaises(StoreError):
            fresh.save_doc("b.md")
        self.assertEqual(self.store.files[MANIFEST_NAME], stored)  # untouched
        self.store.fail_get = False
        fresh.save_doc("b.md")  # store back: manifest re-read, both documents kept
        self.assertEqual(self.manifest()["docs"], ["a.md", "b.md"])

    def test_corrupt_manifest_is_reported_not_overwritten(self):
        self.store.files[MANIFEST_NAME] = b"{not json"
        self.write_doc("a.md")
        with self.assertRaises(StoreError):
            self.make().save_doc("a.md")
        self.assertEqual(self.store.files[MANIFEST_NAME], b"{not json")

    def test_unsafe_stored_names_are_ignored(self):
        self.store.files[MANIFEST_NAME] = json.dumps({"docs": ["../evil.md", "ok.md"], "deleted": []}).encode()
        self.store.files[DOCS_PREFIX + "../evil.md"] = b"x"
        self.store.files[DOCS_PREFIX + "ok.md"] = b"fine"
        self.make().restore()
        self.assertTrue(os.path.exists(os.path.join(self.docs, "ok.md")))
        self.assertFalse(os.path.exists(os.path.join(self._tmp.name, "evil.md")))

    def test_restore_with_store_down_starts_from_disk(self):
        self.write_doc("baked.md")
        self.store.fail_get = True
        summary = self.make().restore()
        self.assertEqual(summary, {"docs": 0, "removed": 0, "logs": 0})
        self.assertTrue(os.path.exists(os.path.join(self.docs, "baked.md")))

    def test_save_doc_rejects_bad_names(self):
        with self.assertRaises(StoreError):
            self.p.save_doc("../x.pdf")
        with self.assertRaises(StoreError):
            self.p.delete_doc("x.exe")

    # -- logs --

    def test_log_lines_are_batched_into_one_timer_and_flushed(self):
        with open(self.log_file, "w") as f:
            f.write('{"q":1}\n')
        self.p.mark_log(self.log_file)
        self.p.mark_log(self.log_file)
        self.assertEqual(len(FakeTimer.instances), 1)
        self.assertTrue(FakeTimer.instances[0].started and FakeTimer.instances[0].daemon)
        self.assertEqual(self.store.puts, [])  # nothing written yet
        FakeTimer.instances[0].fn()
        self.assertEqual(self.store.files[LOGS_PREFIX + "questions-2026-12.log"], b'{"q":1}\n')

    def test_failed_flush_is_retried(self):
        with open(self.log_file, "w") as f:
            f.write("x\n")
        self.store.fail_put = True
        self.p.mark_log(self.log_file)
        FakeTimer.instances[0].fn()
        self.assertTrue(any("could not save" in w for w in self.warnings))
        self.assertEqual(len(FakeTimer.instances), 2)  # retry scheduled
        self.store.fail_put = False
        FakeTimer.instances[1].fn()
        self.assertIn(LOGS_PREFIX + "questions-2026-12.log", self.store.files)

    def test_close_flushes_and_stops_the_timer(self):
        with open(self.log_file, "w") as f:
            f.write("x\n")
        self.p.mark_log(self.log_file)
        self.p.close()
        self.assertTrue(FakeTimer.instances[0].cancelled)
        self.assertIn(LOGS_PREFIX + "questions-2026-12.log", self.store.files)
        self.p.mark_log(self.log_file)  # ignored after close
        self.assertEqual(len(FakeTimer.instances), 1)

    def test_restore_logs_only_when_stored_copy_is_longer(self):
        self.store.files[LOGS_PREFIX + "questions-2026-12.log"] = b"stored line\nsecond\n"
        self.p.restore()
        with open(self.log_file, "rb") as f:
            self.assertEqual(f.read(), b"stored line\nsecond\n")
        self.assertEqual(os.stat(self.log_file).st_mode & 0o777, 0o600)
        with open(self.log_file, "wb") as f:  # disk survived and is ahead of the store
            f.write(b"local is longer than the stored copy\n")
        self.p.restore()
        with open(self.log_file, "rb") as f:
            self.assertEqual(f.read(), b"local is longer than the stored copy\n")

    def test_logs_not_restored_when_disabled(self):
        self.store.files[LOGS_PREFIX + "questions-2026-12.log"] = b"x\n"
        self.p.logs_enabled = False
        self.p.restore()
        self.assertFalse(os.path.exists(self.log_file))


class AnalyticsHookTests(unittest.TestCase):
    def tearDown(self):
        analytics.set_append_hook(None)

    def test_hook_gets_the_monthly_path_after_each_append(self):
        calls = []
        analytics.set_append_hook(calls.append)
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "questions.log")
            analytics.log_feedback(feedback_log=base, vote="up", preview="hi")
            self.assertEqual(calls, analytics.current_log_files(base))
            self.assertTrue(os.path.exists(calls[0]))

    def test_a_failing_hook_never_breaks_logging(self):
        def boom(_path):
            raise RuntimeError("nope")

        analytics.set_append_hook(boom)
        with tempfile.TemporaryDirectory() as tmp:
            analytics.log_feedback(feedback_log=os.path.join(tmp, "f.log"), vote="down", preview=None)
            self.assertEqual(len(os.listdir(tmp)), 1)


class MultiStoreTests(unittest.TestCase):
    def test_reads_fall_through_and_writes_go_to_all(self):
        a, b = MemoryStore(), MemoryStore()
        multi = MultiStore([a, b])
        multi.put("x", b"1")
        self.assertEqual((a.files["x"], b.files["x"]), (b"1", b"1"))
        a.files.clear()
        self.assertEqual(multi.get("x"), b"1")  # first store empty -> second
        a.fail_get = True
        self.assertEqual(multi.get("x"), b"1")  # first store down -> second

    def test_one_store_down_is_tolerated_but_all_down_raises(self):
        a, b = MemoryStore(), MemoryStore()
        multi = MultiStore([a, b])
        a.fail_put = True
        multi.put("x", b"1")
        self.assertEqual(b.files["x"], b"1")
        b.fail_put = True
        with self.assertRaises(StoreError):
            multi.put("y", b"2")
        a.fail_get = b.fail_get = True
        with self.assertRaises(StoreError):
            multi.get("x")

    def test_delete_reaches_every_store(self):
        a, b = MemoryStore(), MemoryStore()
        multi = MultiStore([a, b])
        multi.put("x", b"1")
        multi.delete("x")
        self.assertEqual((a.files, b.files), ({}, {}))


class _Cursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Conn:
    def __init__(self, rows, log):
        self.rows, self.log = rows, log
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def execute(self, sql, params=()):
        s = " ".join(sql.split()).upper()
        self.log.append(s.split(" ")[0])
        if s.startswith("SELECT CONTENT"):
            return _Cursor([(self.rows[params[0]],)] if params[0] in self.rows else [])
        if s.startswith("INSERT"):
            self.rows[params[0]] = bytes(params[1])
        if s.startswith("DELETE"):
            self.rows.pop(params[0], None)
        return _Cursor([])


class PostgresStoreTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.log = {}, []
        self.store = PostgresStore("postgres://x", "ns", connect=lambda: _Conn(self.rows, self.log))

    def test_put_get_delete_use_namespaced_keys(self):
        self.store.put("docs/a.pdf", b"data")
        self.assertEqual(list(self.rows), ["ns/docs/a.pdf"])
        self.assertEqual(self.store.get("docs/a.pdf"), b"data")
        self.assertIsNone(self.store.get("docs/missing.pdf"))
        self.store.delete("docs/a.pdf")
        self.assertEqual(self.rows, {})

    def test_table_is_created_once(self):
        self.store.put("a", b"1")
        self.store.get("a")
        self.assertEqual(self.log.count("CREATE"), 1)

    def test_errors_become_store_errors(self):
        def broken():
            raise OSError("connection refused")

        with self.assertRaises(StoreError):
            PostgresStore("postgres://x", "ns", connect=broken).get("a")


class FakeGithub:
    """Just enough of the contents API: GET (json or raw), PUT with sha check, DELETE."""

    def __init__(self):
        self.files = {}  # path -> (bytes, sha)
        self.counter = 0
        self.calls = []

    def __call__(self, method, url, headers, body=None):
        parsed = urllib.parse.urlparse(url)
        path = urllib.parse.unquote(parsed.path.split("/contents/", 1)[1])
        self.calls.append((method, path))
        assert headers["Authorization"] == "Bearer tok"
        if method == "GET":
            if path not in self.files:
                return 404, b"{}"
            data, sha = self.files[path]
            if "raw" in headers["Accept"]:
                return 200, data
            return 200, json.dumps({"sha": sha, "content": ""}).encode()
        payload = json.loads(body)
        if method == "PUT":
            import base64

            if path in self.files and payload.get("sha") != self.files[path][1]:
                return (409 if payload.get("sha") else 422), b"{}"
            self.counter += 1
            sha = f"sha{self.counter}"
            self.files[path] = (base64.b64decode(payload["content"]), sha)
            return 201, json.dumps({"content": {"sha": sha}}).encode()
        if method == "DELETE":
            if path not in self.files or payload.get("sha") != self.files[path][1]:
                return 409, b"{}"
            del self.files[path]
            return 200, b"{}"
        return 400, b"{}"


class GithubStoreTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeGithub()
        self.store = GithubStore("owner/repo", "tok", "main", "bot-data/docs-rag", request=self.api)

    def test_create_update_read_delete(self):
        self.store.put("docs/My Guide.pdf", b"v1", "msg")
        self.assertIn("bot-data/docs-rag/docs/My Guide.pdf", self.api.files)
        self.store.put("docs/My Guide.pdf", b"v2", "msg")  # cached sha -> update
        self.assertEqual(self.store.get("docs/My Guide.pdf"), b"v2")
        self.store.delete("docs/My Guide.pdf")
        self.assertEqual(self.api.files, {})
        self.assertIsNone(self.store.get("docs/My Guide.pdf"))

    def test_binary_content_round_trips(self):
        blob = bytes(range(256)) * 10
        self.store.put("docs/b.pdf", blob)
        self.assertEqual(self.store.get("docs/b.pdf"), blob)

    def test_stale_sha_is_refreshed_once(self):
        self.store.put("a.md", b"1")
        other = GithubStore("owner/repo", "tok", "main", "bot-data/docs-rag", request=self.api)
        other.put("a.md", b"2")  # someone else changed it
        self.store.put("a.md", b"3")  # our cached sha is stale -> 409 -> lookup -> retry
        self.assertEqual(self.api.files["bot-data/docs-rag/a.md"][0], b"3")

    def test_existing_file_without_cached_sha_is_found(self):
        self.api.files["bot-data/docs-rag/a.md"] = (b"old", "shaX")
        self.store.put("a.md", b"new")
        self.assertEqual(self.api.files["bot-data/docs-rag/a.md"][0], b"new")

    def test_delete_of_missing_file_is_a_no_op(self):
        self.store.delete("nothing.md")

    def test_http_errors_become_store_errors(self):
        store = GithubStore("o/r", "tok", request=lambda *a, **k: (500, b""))
        with self.assertRaises(StoreError):
            store.get("a")
        with self.assertRaises(StoreError):
            store.put("a", b"x")


class BuildPersistenceTests(unittest.TestCase):
    def cfg(self, **env):
        base = {"BOT_TOKEN": "t"}
        base.update(env)
        return load_config(base)

    def test_off_by_default(self):
        self.assertIsNone(build_persistence(self.cfg(), lambda: []))

    def test_postgres_and_github_combine(self):
        config = self.cfg(PERSIST="postgres,github", DATABASE_URL="postgres://x", PERSIST_GITHUB_REPO="o/r", PERSIST_GITHUB_TOKEN="t")
        p = build_persistence(config, lambda: [])
        self.assertEqual(p.store.label, "postgres+github")
        self.assertFalse(p.logs_enabled)  # raw questions are not committed to GitHub by default

    def test_postgres_saves_logs_by_default(self):
        p = build_persistence(self.cfg(DATABASE_URL="postgres://x"), lambda: [])
        self.assertEqual(p.store.label, "postgres")
        self.assertTrue(p.logs_enabled)


if __name__ == "__main__":
    unittest.main()
