"""Passphrase gate: until a person sends the passphrase, the bot ignores them.

The right passphrase grants access to the bot (not admin rights: admins can
replace the documents). Owners (ADMIN_IDS) bypass the gate and are the only
people who can manage it: set the passphrase, list the granted people, revoke.

Owners can also create single-use invite codes that expire (INVITE_HOURS,
default 24). A code works once, for one person, and carries a role: "user"
(uses the bot, like the passphrase) or "admin" (also manages the documents).
Only a sha256 of a code is stored.

The passphrase is stored only as a scrypt hash, in an access list kept in
Postgres (never in a GitHub repo: it holds Telegram ids). ADMIN_PASSPHRASE is
the fallback when none is saved. Without Postgres the grants live in memory
and are lost on restart. ACCESS_GATE=off disables the gate.

Synchronous on purpose: the bot calls these methods through asyncio.to_thread
when they touch the database.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time

MIN_LENGTH = 8
MAX_LENGTH = 128
MAX_TRIES = 5
LOCKOUT_SECONDS = 15 * 60
ACCESS_FILE = "access.json"
INVITE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L look-alikes
INVITE_LENGTH = 12
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _KEY_LEN = 16384, 8, 1, 64


def hash_passphrase(passphrase: str) -> str:
    """'scrypt$N$r$p$salt$hash' (base64 parts) for a new passphrase."""
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_LEN)
    parts = ["scrypt", str(_SCRYPT_N), str(_SCRYPT_R), str(_SCRYPT_P),
             base64.b64encode(salt).decode("ascii"), base64.b64encode(key).decode("ascii")]
    return "$".join(parts)


def verify_hash(passphrase: str, stored: str) -> bool:
    """True when `passphrase` matches the stored hash (constant-time compare)."""
    parts = str(stored or "").split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.b64decode(parts[4])
        expected = base64.b64decode(parts[5])
        key = hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(key, expected)


def verify_plain(passphrase: str, plain: str) -> bool:
    """Compare against the plain-text env fallback: both sides hashed with one salt, so the compare is constant-time."""
    salt = secrets.token_bytes(16)
    a = hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_LEN)
    b = hashlib.scrypt(plain.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_LEN)
    return hmac.compare_digest(a, b)


def check_new_passphrase(text: str) -> str | None:
    """None when the text is an acceptable new passphrase, otherwise the reason to show the owner."""
    value = (text or "").strip()
    if len(value) < MIN_LENGTH:
        return f"Use at least {MIN_LENGTH} characters."
    if len(value) > MAX_LENGTH:
        return f"At most {MAX_LENGTH} characters."
    return None


def generate_invite_code() -> str:
    """12 random characters without look-alikes."""
    return "".join(secrets.choice(INVITE_ALPHABET) for _ in range(INVITE_LENGTH))


def format_invite_code(code: str) -> str:
    """XXXX-XXXX-XXXX."""
    return "-".join(code[i:i + 4] for i in range(0, len(code), 4))


def normalize_invite_code(text: str) -> str | None:
    """The bare 12 characters, or None when the text cannot be an invite code."""
    value = "".join(ch for ch in (text or "").upper() if not ch.isspace() and ch != "-")
    if len(value) != INVITE_LENGTH or any(ch not in INVITE_ALPHABET for ch in value):
        return None
    return value


def hash_invite_code(code: str) -> str:
    """sha256 hex of the bare code (what is stored)."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def owner_ids(config) -> set[int]:
    """ADMIN_IDS as set at start-up. config.admin_ids also gets people with an admin invite."""
    owners = getattr(config, "owner_ids", None)
    if owners is None:
        owners = set(config.admin_ids)
        config.owner_ids = owners
    return owners


def is_owner(config, user_id) -> bool:
    """True for the ADMIN_IDS owners (not for people who only hold an admin invite)."""
    return user_id is not None and int(user_id) in owner_ids(config)


def name_of(first: str | None, last: str | None, username: str | None) -> str:
    """Display name for the list: @username, else first + last name (max 60 chars)."""
    if username:
        return f"@{username}"[:60]
    return " ".join(p for p in (first, last) if p)[:60]


class AccessBackend:
    """The access list as one JSON file in a store (the Postgres store in production)."""

    def __init__(self, store) -> None:
        """`store` needs get(name) -> bytes | None and put(name, data, message)."""
        self._store = store

    def load(self) -> dict | None:
        """The stored access list, or None when nothing is stored yet."""
        raw = self._store.get(ACCESS_FILE)
        return json.loads(raw.decode("utf-8")) if raw else None

    def save(self, data: dict) -> None:
        """Write the whole access list back."""
        body = json.dumps({"version": 1, **data}, indent=1, ensure_ascii=False).encode("utf-8")
        self._store.put(ACCESS_FILE, body, "Update access list")


def _stamp(clock) -> str:
    """UTC timestamp for the list, e.g. 2026-12-02T19:08:00Z."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))


class Access:
    """The gate's state: passphrase, granted people, failed-try lockouts, owner arming."""

    def __init__(self, config, backend: AccessBackend | None = None, clock=time.time) -> None:
        """`backend` None = memory only. `clock` is injectable for tests."""
        self._config = config
        self._backend = backend
        self._clock = clock
        self._lock = threading.RLock()
        self._data: dict = {"passphrase": None, "users": [], "invites": []}
        owner_ids(config)  # remember the owners before admin grants are added to admin_ids
        self._loaded = backend is None
        self._tries: dict[str, dict] = {}
        self._armed: set[str] = set()

    # ---- state -------------------------------------------------------------

    def load(self) -> None:
        """Read the stored list. Raises when the store cannot be read: the caller fails closed."""
        with self._lock:
            if self._loaded:
                return
            stored = self._backend.load()
            if stored:
                passphrase = stored.get("passphrase")
                users = stored.get("users") or []
                self._data = {
                    "passphrase": passphrase if isinstance(passphrase, dict) and isinstance(passphrase.get("hash"), str) else None,
                    "users": [u for u in users if isinstance(u, dict) and "id" in u],
                    "invites": [i for i in (stored.get("invites") or []) if isinstance(i, dict) and "hash" in i],
                }
            self._loaded = True
            self._sync_admins()

    def _sync_admins(self) -> None:
        """Only the admin role counts as admin elsewhere: owners + admin-role people (in place)."""
        admins = set(owner_ids(self._config))
        admins.update(int(u["id"]) for u in self._data["users"] if u.get("role") == "admin")
        self._config.admin_ids.clear()
        self._config.admin_ids.update(admins)

    def _active_invites(self) -> list[dict]:
        """Unused invites that have not expired."""
        now = _stamp(self._clock)
        return [i for i in self._data["invites"] if str(i.get("expiresAt", "")) > now]

    def enabled(self) -> bool:
        """True when the gate is on (ACCESS_GATE)."""
        return bool(self._config.access_gate)

    def persistent(self) -> bool:
        """True when grants are saved (Postgres configured)."""
        return self._backend is not None

    def passphrase_source(self) -> str:
        """'saved' (set from Telegram), 'env' (ADMIN_PASSPHRASE) or 'none'."""
        if self._data["passphrase"]:
            return "saved"
        return "env" if self._config.admin_passphrase else "none"

    def is_granted(self, user_id) -> bool:
        """True when this person has the passphrase (in memory; no database call)."""
        uid = str(user_id)
        return any(str(u["id"]) == uid for u in self._data["users"])

    def list_users(self) -> list[dict]:
        """Copies of the granted entries: {id, name, at, role}."""
        return [{**u, "role": "admin" if u.get("role") == "admin" else "user"} for u in self._data["users"]]

    def list_invites(self) -> list[dict]:
        """Unused, unexpired invites: {id, role, createdAt, expiresAt}. Never the code."""
        return [{k: i.get(k) for k in ("id", "role", "createdAt", "expiresAt")} for i in self._active_invites()]

    def locked_for(self, user_id) -> float:
        """Seconds left in this person's lockout, 0 when not locked."""
        t = self._tries.get(str(user_id))
        if not t or not t.get("until"):
            return 0.0
        left = t["until"] - self._clock()
        if left <= 0:
            self._tries.pop(str(user_id), None)
            return 0.0
        return left

    # ---- passphrase attempts ----------------------------------------------

    def _check(self, attempt: str) -> bool:
        """Compare an attempt with the saved hash, or with ADMIN_PASSPHRASE when none is saved."""
        if self._data["passphrase"]:
            return verify_hash(attempt, self._data["passphrase"]["hash"])
        if self._config.admin_passphrase:
            return verify_plain(attempt, self._config.admin_passphrase)
        return False

    def attempt(self, user_id, name: str, text: str) -> dict:
        """Try an invite code or the passphrase for a person.

        Returns one of: {"ok": True, "role": "user"|"admin"[, "invite": True]},
        {"ok": False, "locked": seconds}, {"ok": False, "left": tries},
        {"ok": False, "none": True}. A correct attempt is saved to the list
        (a used code is removed in the same write); if saving fails the grant
        is rolled back and the exception propagates.
        """
        uid = str(user_id)
        with self._lock:
            wait = self.locked_for(uid)
            if wait:
                return {"ok": False, "locked": wait}
            attempt = (text or "").strip()
            code = normalize_invite_code(attempt)
            if code:
                digest = hash_invite_code(code)
                invite = next((i for i in self._active_invites() if i.get("hash") == digest), None)
                if invite is not None:
                    return self._grant(uid, name, "admin" if invite.get("role") == "admin" else "user", invite)
            source = self.passphrase_source()
            if source == "none" and not self._active_invites():
                return {"ok": False, "none": True}
            if source == "none" or not self._check(attempt):
                t = self._tries.setdefault(uid, {"fails": 0, "until": 0.0})
                t["fails"] += 1
                if t["fails"] >= MAX_TRIES:
                    t["until"] = self._clock() + LOCKOUT_SECONDS
                    t["fails"] = 0
                    return {"ok": False, "locked": LOCKOUT_SECONDS}
                return {"ok": False, "left": MAX_TRIES - t["fails"]}
            return self._grant(uid, name, "user", None)

    def _grant(self, uid: str, name: str, role: str, invite: dict | None) -> dict:
        """Save the grant (and spend the invite). An admin grant upgrades a user; a user grant never downgrades."""
        before_users, before_invites = self._data["users"], self._data["invites"]
        users = [dict(u) for u in before_users]
        existing = next((u for u in users if str(u["id"]) == uid), None)
        if existing is not None:
            if role == "admin":
                existing["role"] = "admin"
            existing.setdefault("role", "user")
        else:
            users.append({"id": uid, "name": name, "at": _stamp(self._clock), "role": role})
        self._data["users"] = users
        if invite is not None:
            self._data["invites"] = [i for i in before_invites if i.get("id") != invite.get("id")]
        try:
            self._save()
        except Exception:
            self._data["users"], self._data["invites"] = before_users, before_invites
            raise
        self._tries.pop(uid, None)
        self._sync_admins()
        final = next(u for u in users if str(u["id"]) == uid).get("role", "user")
        result = {"ok": True, "role": "admin" if final == "admin" else "user"}
        if invite is not None:
            result["invite"] = True
        return result

    def create_invite(self, role: str = "user") -> dict:
        """New single-use code: {id, code 'XXXX-XXXX-XXXX', expiresAt, hours, role}. Shown once, never stored."""
        code = generate_invite_code()
        hours = int(getattr(self._config, "invite_hours", 24) or 24)
        kind = "admin" if role == "admin" else "user"
        invite = {
            "id": secrets.token_hex(4),
            "hash": hash_invite_code(code),
            "role": kind,
            "createdAt": _stamp(self._clock),
            "expiresAt": _stamp(lambda: self._clock() + hours * 3600),
        }
        with self._lock:
            before = self._data["invites"]
            self._data["invites"] = [*self._active_invites(), invite]
            try:
                self._save()
            except Exception:
                self._data["invites"] = before
                raise
        return {"id": invite["id"], "code": format_invite_code(code), "expiresAt": invite["expiresAt"], "hours": hours, "role": kind}

    def revoke_invite(self, invite_id) -> bool:
        """Cancel an unused code. True when one was removed."""
        with self._lock:
            before = self._data["invites"]
            self._data["invites"] = [i for i in before if i.get("id") != str(invite_id)]
            if len(self._data["invites"]) == len(before):
                return False
            try:
                self._save()
            except Exception:
                self._data["invites"] = before
                raise
            return True

    def set_passphrase(self, text: str) -> None:
        """Save a new passphrase (owner). Raises ValueError for a bad one, or the store's error."""
        problem = check_new_passphrase(text)
        if problem:
            raise ValueError(problem)
        with self._lock:
            previous = self._data["passphrase"]
            self._data["passphrase"] = {"hash": hash_passphrase(text.strip()), "changedAt": _stamp(self._clock)}
            try:
                self._save()
            except Exception:
                self._data["passphrase"] = previous
                raise

    def revoke(self, user_id) -> bool:
        """Remove a granted person. True when someone was removed."""
        uid = str(user_id)
        with self._lock:
            before = self._data["users"]
            self._data["users"] = [u for u in before if str(u["id"]) != uid]
            if len(self._data["users"]) == len(before):
                return False
            try:
                self._save()
            except Exception:
                self._data["users"] = before
                raise
            self._sync_admins()
            return True

    def wipe(self) -> None:
        """Forget the saved passphrase, every granted person, every invite code and
        all failed-try lockouts. Owners (ADMIN_IDS) and ADMIN_PASSPHRASE from the
        environment are not part of the list and stay. When the stored list cannot
        be written nothing changes and the store's error is raised."""
        with self._lock:
            previous = self._data
            self._data = {"passphrase": None, "users": [], "invites": []}
            try:
                self._save()
            except Exception:
                self._data = previous
                raise
            self._tries.clear()
            self._armed.clear()
            self._sync_admins()

    # ---- owner arming ------------------------------------------------------

    def arm(self, user_id) -> None:
        """/passphrase: the owner's next private message becomes the new passphrase."""
        with self._lock:
            self._armed.add(str(user_id))

    def disarm(self, user_id) -> None:
        """Cancel the armed prompt for this owner."""
        with self._lock:
            self._armed.discard(str(user_id))

    def is_armed(self, user_id) -> bool:
        """True while the owner's next message is waiting to be taken as the passphrase."""
        return str(user_id) in self._armed

    # ---- storage -----------------------------------------------------------

    def _save(self) -> None:
        """Write the list through the backend (no-op in memory mode)."""
        if self._backend is not None:
            self._backend.save(self._data)
