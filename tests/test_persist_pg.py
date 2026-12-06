"""Real-Postgres test for PostgresStore (skipped unless TEST_DATABASE_URL is set).

CI runs it against a postgres service container. It refuses any host that is
not localhost, so a wrong environment variable can never touch a real database.
"""
import os
import unittest
import urllib.parse
import uuid

from src.persist import PostgresStore, StoreError

URL = os.environ.get("TEST_DATABASE_URL", "")


def _local(url: str) -> bool:
    return (urllib.parse.urlparse(url).hostname or "") in ("localhost", "127.0.0.1", "::1")


try:
    import psycopg  # noqa: F401

    HAVE_DRIVER = True
except ImportError:
    HAVE_DRIVER = False


@unittest.skipUnless(URL and HAVE_DRIVER, "set TEST_DATABASE_URL (and install psycopg) to run")
class RealPostgresTests(unittest.TestCase):
    def setUp(self):
        if not _local(URL):
            self.fail("TEST_DATABASE_URL must point at localhost")
        self.ns = f"test-{uuid.uuid4().hex[:8]}"
        self.store = PostgresStore(URL, self.ns)
        self.store.get("_init")  # creates the table, so tearDown can always clean up
    def tearDown(self):
        import psycopg

        with psycopg.connect(URL) as conn:
            conn.execute("DELETE FROM bot_files WHERE name LIKE %s", (self.ns + "/%",))

    def test_round_trip_of_binary_data(self):
        blob = bytes(range(256)) * 100
        self.store.put("docs/a.pdf", blob)
        self.assertEqual(self.store.get("docs/a.pdf"), blob)

    def test_overwrite_and_delete(self):
        self.store.put("x", b"one")
        self.store.put("x", b"two")
        self.assertEqual(self.store.get("x"), b"two")
        self.store.delete("x")
        self.assertIsNone(self.store.get("x"))
        self.store.delete("x")  # deleting a missing row is fine

    def test_namespaces_do_not_see_each_other(self):
        other = PostgresStore(URL, self.ns + "-other")
        self.store.put("x", b"mine")
        self.assertIsNone(other.get("x"))

    def test_list_names_by_prefix_in_one_namespace(self):
        other = PostgresStore(URL, self.ns + "-other")
        for name in ("logs/a.log", "logs/b.log", "docs/c.md", "logsx/d.log"):
            self.store.put(name, b"1")
        other.put("logs/z.log", b"1")
        self.assertEqual(self.store.list_names("logs/"), ["logs/a.log", "logs/b.log"])
        self.assertEqual(self.store.list_names("nothing/"), [])

    def test_list_names_treats_percent_and_underscore_literally(self):
        self.store.put("logs/a_b.log", b"1")
        self.store.put("logs/axb.log", b"1")
        self.assertEqual(self.store.list_names("logs/a_"), ["logs/a_b.log"])
        self.assertEqual(self.store.list_names("logs/%"), [])

    def test_bad_connection_is_a_store_error(self):
        bad = PostgresStore("postgresql://nobody@127.0.0.1:1/none", self.ns)
        with self.assertRaises(StoreError):
            bad.get("x")


if __name__ == "__main__":
    unittest.main()
