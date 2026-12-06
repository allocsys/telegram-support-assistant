"""Tests for the passphrase gate (src/access.py): hashing, lockout, grants,
owner management and the saved-list round trip. No Telegram needed."""
import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from src.access import (
    LOCKOUT_SECONDS,
    MAX_TRIES,
    Access,
    AccessBackend,
    check_new_passphrase,
    hash_passphrase,
    is_owner,
    name_of,
    verify_hash,
    verify_plain,
)


@contextmanager
def raises(exc):
    """Stand-in for pytest.raises: CI runs these with unittest, which has no pytest."""
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} was not raised")


class FakeStore:
    """Stands in for the Postgres store: a dict of name -> bytes."""

    def __init__(self, fail_put=False):
        self.rows = {}
        self.fail_put = fail_put

    def get(self, name):
        return self.rows.get(name)

    def put(self, name, data, message=""):
        if self.fail_put:
            raise RuntimeError("db down")
        self.rows[name] = data


def make_config(**over):
    base = dict(access_gate=True, admin_passphrase="", admin_ids={7})
    base.update(over)
    return SimpleNamespace(**base)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_scrypt_hash_matches_only_the_right_passphrase():
    stored = hash_passphrase("correct horse")
    assert verify_hash("correct horse", stored) is True
    assert verify_hash("wrong horse!!", stored) is False
    assert verify_hash("anything", "not-a-hash") is False


def test_plain_fallback_compare():
    assert verify_plain("env pass 1", "env pass 1") is True
    assert verify_plain("env pass 2", "env pass 1") is False


def test_passphrase_length_rules():
    assert "at least 8" in check_new_passphrase("short")
    assert check_new_passphrase("long enough") is None
    assert "At most 128" in check_new_passphrase("x" * 129)


def test_owners_are_admin_ids():
    cfg = make_config()
    assert is_owner(cfg, 7) is True
    assert is_owner(cfg, "7") is True  # strings are tolerated
    assert is_owner(cfg, 8) is False
    assert is_owner(cfg, None) is False


def test_display_name_prefers_username():
    assert name_of("Ann", "Lee", "annl") == "@annl"
    assert name_of("Ann", "Lee", None) == "Ann Lee"
    assert name_of(None, None, None) == ""


def test_right_passphrase_grants_and_is_saved():
    store = FakeStore()
    access = Access(make_config(), AccessBackend(store), clock=Clock())
    access.load()
    access.set_passphrase("open sesame")
    assert access.is_granted(55) is False
    assert access.attempt(55, "@ann", "open sesame") == {"ok": True, "role": "user"}
    assert access.is_granted(55) is True
    saved = json.loads(store.rows["access.json"])
    assert saved["users"][0]["id"] == "55"
    assert saved["users"][0]["name"] == "@ann"


def test_granted_list_survives_a_restart():
    store = FakeStore()
    first = Access(make_config(), AccessBackend(store), clock=Clock())
    first.load()
    first.set_passphrase("open sesame")
    first.attempt(55, "@ann", "open sesame")
    second = Access(make_config(), AccessBackend(store), clock=Clock())
    second.load()
    assert second.is_granted(55) is True
    assert second.passphrase_source() == "saved"


def test_five_wrong_tries_lock_for_fifteen_minutes():
    clock = Clock()
    access = Access(make_config(admin_passphrase="open sesame"), clock=clock)
    for i in range(1, MAX_TRIES):
        assert access.attempt(9, "x", "nope") == {"ok": False, "left": MAX_TRIES - i}
    locked = access.attempt(9, "x", "nope")
    assert locked["locked"] == LOCKOUT_SECONDS
    assert access.attempt(9, "x", "open sesame")["locked"] > 0  # right one still blocked
    clock.t += LOCKOUT_SECONDS
    assert access.attempt(9, "x", "open sesame") == {"ok": True, "role": "user"}


def test_env_fallback_passphrase_when_none_is_saved():
    access = Access(make_config(admin_passphrase="env pass 1"))
    access.load()
    assert access.passphrase_source() == "env"
    assert access.attempt(3, "x", "env pass 1") == {"ok": True, "role": "user"}


def test_no_passphrase_anywhere_reports_none():
    access = Access(make_config())
    access.load()
    assert access.passphrase_source() == "none"
    assert access.attempt(3, "x", "anything") == {"ok": False, "none": True}


def test_failed_save_rolls_the_grant_back():
    store = FakeStore(fail_put=True)
    access = Access(make_config(admin_passphrase="open sesame"), AccessBackend(store), clock=Clock())
    access.load()
    with raises(RuntimeError):
        access.attempt(4, "x", "open sesame")
    assert access.is_granted(4) is False


def test_revoke_removes_and_saves():
    store = FakeStore()
    store.rows["access.json"] = json.dumps({"version": 1, "passphrase": None,
                                            "users": [{"id": "5", "name": "Bo", "at": "2026-01-01T00:00:00Z"}]}).encode()
    access = Access(make_config(), AccessBackend(store), clock=Clock())
    access.load()
    assert access.is_granted(5) is True
    assert access.revoke(5) is True
    assert access.is_granted(5) is False
    assert access.revoke(5) is False
    assert json.loads(store.rows["access.json"])["users"] == []


def test_owner_arming_round_trip():
    access = Access(make_config())
    access.arm(7)
    assert access.is_armed(7) is True
    access.disarm(7)
    assert access.is_armed(7) is False


def test_set_passphrase_rejects_short_text():
    access = Access(make_config())
    with raises(ValueError):
        access.set_passphrase("short")


def test_gate_off_is_reported():
    assert Access(make_config(access_gate=False)).enabled() is False


# ---- invite codes ----------------------------------------------------------

from src.access import format_invite_code, hash_invite_code, normalize_invite_code  # noqa: E402


def make_access(store=None, **over):
    cfg = make_config(**over)
    clock = Clock()
    access = Access(cfg, AccessBackend(store) if store is not None else None, clock=clock)
    access.load()
    return access, cfg, clock


def test_invite_code_format():
    assert normalize_invite_code("abcd-efgh-jkmn") == "ABCDEFGHJKMN"
    assert normalize_invite_code(" ABCD EFGH JKMN ") == "ABCDEFGHJKMN"
    assert normalize_invite_code("ABCD-EFGH-JKM0") is None
    assert normalize_invite_code("short") is None
    assert format_invite_code("ABCDEFGHJKMN") == "ABCD-EFGH-JKMN"
    assert len(hash_invite_code("ABCDEFGHJKMN")) == 64


def test_user_code_lets_one_person_in_once_and_stores_only_a_hash():
    store = FakeStore()
    access, cfg, _ = make_access(store)
    inv = access.create_invite("user")
    assert len(inv["code"]) == 14 and inv["role"] == "user"
    assert inv["code"].replace("-", "").encode() not in store.rows["access.json"]
    assert len(access.list_invites()) == 1
    assert access.attempt(21, "Bo", inv["code"].lower()) == {"ok": True, "invite": True, "role": "user"}
    assert access.is_granted(21)
    assert 21 not in cfg.admin_ids
    assert access.list_invites() == []
    assert access.attempt(22, "Cy", inv["code"])["ok"] is False


def test_admin_code_makes_an_admin_but_not_an_owner_and_revoke_ends_it():
    access, cfg, _ = make_access(FakeStore())
    inv = access.create_invite("admin")
    assert access.attempt(30, "Di", inv["code"])["role"] == "admin"
    assert cfg.admin_ids == {7, 30}
    assert is_owner(cfg, 30) is False and is_owner(cfg, 7) is True
    assert access.revoke(30) is True
    assert cfg.admin_ids == {7}


def test_admin_code_upgrades_a_user_and_a_user_code_never_downgrades():
    access, cfg, _ = make_access(FakeStore(), admin_passphrase="open sesame")
    assert access.attempt(40, "Ed", "open sesame")["role"] == "user"
    assert 40 not in cfg.admin_ids
    access.attempt(40, "Ed", access.create_invite("admin")["code"])
    assert 40 in cfg.admin_ids
    access.attempt(40, "Ed", access.create_invite("user")["code"])
    assert 40 in cfg.admin_ids


def test_admin_grants_survive_a_reload():
    store = FakeStore()
    access, _, _ = make_access(store)
    access.attempt(31, "Fy", access.create_invite("admin")["code"])
    _, cfg2, _ = make_access(store)
    assert cfg2.admin_ids == {7, 31}


def test_expired_code_does_not_work_and_is_not_listed():
    access, _, clock = make_access(FakeStore(), invite_hours=1)
    inv = access.create_invite("user")
    clock.t += 2 * 3600
    assert access.list_invites() == []
    assert access.attempt(50, "Gus", inv["code"])["ok"] is False


def test_none_only_when_nothing_is_set_up_and_wrong_codes_count_toward_lockout():
    access, _, _ = make_access(FakeStore())
    assert access.attempt(60, "Hal", "ABCD-EFGH-JKMN") == {"ok": False, "none": True}
    access.create_invite("user")
    assert access.attempt(60, "Hal", "ABCD-EFGH-JKMN")["left"] == MAX_TRIES - 1


def test_failed_save_rolls_back_and_keeps_the_code_usable():
    store = FakeStore()
    access, _, _ = make_access(store)
    inv = access.create_invite("user")
    store.fail_put = True
    with raises(RuntimeError):
        access.attempt(70, "Ivy", inv["code"])
    assert access.is_granted(70) is False
    assert len(access.list_invites()) == 1
    store.fail_put = False
    assert access.attempt(70, "Ivy", inv["code"])["ok"] is True


def test_revoke_invite():
    access, _, _ = make_access(FakeStore())
    inv = access.create_invite("user")
    assert access.revoke_invite(inv["id"]) is True
    assert access.revoke_invite(inv["id"]) is False
    assert access.list_invites() == []


class TestAccessModule(unittest.TestCase):
    """unittest only collects TestCase classes, so each test_* function above runs through here
    (CI uses `unittest discover`; pytest still runs the plain functions too)."""


def _as_method(fn):
    return lambda self: fn()


for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(TestAccessModule, _name, _as_method(_fn))
