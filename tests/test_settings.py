"""Admin settings kept in durable storage (stdlib only)."""
import json
import unittest

from src.persist import SETTINGS_NAME, Persistence, StoreError


class MemoryStore:
    label = "memory"

    def __init__(self):
        self.files = {}
        self.fail_get = False
        self.fail_put = False

    def get(self, name):
        if self.fail_get:
            raise StoreError("store down")
        return self.files.get(name)

    def put(self, name, data, message=""):
        if self.fail_put:
            raise StoreError("store down")
        self.files[name] = bytes(data)

    def delete(self, name):
        self.files.pop(name, None)

    def close(self):
        pass


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.warnings = []
        self.p = Persistence(self.store, "docs", warn=self.warnings.append)

    def test_nothing_stored_means_no_settings(self):
        self.assertEqual(self.p.load_settings(), {})

    def test_save_then_load_round_trip(self):
        self.p.save_settings({"group_mode": "all"})
        self.assertEqual(self.p.load_settings(), {"group_mode": "all"})
        stored = json.loads(self.store.files[SETTINGS_NAME])
        self.assertEqual(stored["settings"], {"group_mode": "all"})

    def test_none_removes_a_key_and_others_are_kept(self):
        self.p.save_settings({"group_mode": "all", "other": 1})
        self.p.save_settings({"group_mode": None})
        self.assertEqual(self.p.load_settings(), {"other": 1})

    def test_unreadable_store_loads_empty_with_a_warning(self):
        self.store.fail_get = True
        self.assertEqual(self.p.load_settings(), {})
        self.assertTrue(any("could not read the stored settings" in w for w in self.warnings))

    def test_save_raises_when_the_store_refuses(self):
        self.store.fail_put = True
        with self.assertRaises(StoreError):
            self.p.save_settings({"group_mode": "mention"})

    def test_corrupt_stored_settings_are_not_overwritten(self):
        self.store.files[SETTINGS_NAME] = b"not json"
        self.assertEqual(self.p.load_settings(), {})
        with self.assertRaises(StoreError):
            self.p.save_settings({"group_mode": "all"})
        self.assertEqual(self.store.files[SETTINGS_NAME], b"not json")


if __name__ == "__main__":
    unittest.main()
