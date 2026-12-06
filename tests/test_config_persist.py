"""Persistence settings (PERSIST, DATABASE_URL, PERSIST_GITHUB_*)."""
import unittest

from src.config import load_config


def cfg(**env):
    base = {"BOT_TOKEN": "t"}
    base.update(env)
    return load_config(base).persist


class PersistConfigTests(unittest.TestCase):
    def test_off_by_default(self):
        p = cfg()
        self.assertEqual(p.backends, [])

    def test_database_url_turns_postgres_on(self):
        p = cfg(DATABASE_URL="postgres://u:p@h/db")
        self.assertEqual(p.backends, ["postgres"])
        self.assertTrue(p.logs)
        self.assertEqual(p.flush_seconds, 60)
        self.assertEqual(p.namespace, "telegram-docs-rag-bot")

    def test_github_repo_and_token_turn_github_on(self):
        p = cfg(PERSIST_GITHUB_REPO="me/data", PERSIST_GITHUB_TOKEN="tok")
        self.assertEqual(p.backends, ["github"])
        self.assertFalse(p.logs)  # raw questions are not committed by default
        self.assertEqual(p.flush_seconds, 600)
        self.assertEqual((p.github_branch, p.github_path), ("main", "bot-data/docs-rag"))

    def test_postgres_wins_when_both_are_available_and_persist_is_unset(self):
        p = cfg(DATABASE_URL="postgres://x", PERSIST_GITHUB_REPO="me/data", PERSIST_GITHUB_TOKEN="tok")
        self.assertEqual(p.backends, ["postgres"])

    def test_explicit_off_beats_everything(self):
        for value in ("off", "none", "false", "0"):
            self.assertEqual(cfg(PERSIST=value, DATABASE_URL="postgres://x").backends, [])

    def test_both_backends(self):
        p = cfg(PERSIST="github, postgres", DATABASE_URL="postgres://x", PERSIST_GITHUB_REPO="me/data", PERSIST_GITHUB_TOKEN="t")
        self.assertEqual(p.backends, ["github", "postgres"])

    def test_persist_logs_override_and_path_cleanup(self):
        p = cfg(
            PERSIST_GITHUB_REPO="me/data",
            PERSIST_GITHUB_TOKEN="t",
            PERSIST_LOGS="true",
            PERSIST_GITHUB_PATH="/custom/dir/",
            PERSIST_GITHUB_BRANCH="data",
            PERSIST_FLUSH_SECONDS="30",
            PERSIST_NAMESPACE="client-a",
        )
        self.assertTrue(p.logs)
        self.assertEqual((p.github_path, p.github_branch, p.flush_seconds, p.namespace), ("custom/dir", "data", 30, "client-a"))
        self.assertFalse(cfg(DATABASE_URL="postgres://x", PERSIST_LOGS="no").logs)

    def test_invalid_values_fail_clearly(self):
        with self.assertRaises(ValueError):
            cfg(PERSIST="mysql")
        with self.assertRaises(ValueError):
            cfg(PERSIST="postgres")  # no DATABASE_URL
        with self.assertRaises(ValueError):
            cfg(PERSIST="github", PERSIST_GITHUB_REPO="not-a-repo", PERSIST_GITHUB_TOKEN="t")
        with self.assertRaises(ValueError):
            cfg(PERSIST="github", PERSIST_GITHUB_REPO="me/data")  # no token
        with self.assertRaises(ValueError):
            cfg(DATABASE_URL="postgres://x", PERSIST_FLUSH_SECONDS="1")
        with self.assertRaises(ValueError):
            cfg(DATABASE_URL="postgres://x", PERSIST_FLUSH_SECONDS="soon")


if __name__ == "__main__":
    unittest.main()
