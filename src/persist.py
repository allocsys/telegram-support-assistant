"""Durable storage for hosts whose disk is wiped on every redeploy.

The bot keeps working on plain files (the documents in DOCS_DIR and the
monthly logs). This module mirrors them to a durable store and brings them
back at start-up, so admin uploads, deletions and logs survive a redeploy.
The vector index is not stored: it is rebuilt from the documents.

Two stores exist (PERSIST=postgres | github | postgres,github):

  postgres - one row per file in a `bot_files` table (needs DATABASE_URL)
  github   - one file per path in a repo the client owns, through the GitHub
             contents API (versioned: the client also gets a history)

With both, writes go to each and reads take the first store that has the file.
A store that is down never stops the bot: restore errors are logged and the
bot starts from the files it was deployed with, failed log writes are retried
on the next flush, and a failed document save is reported to the admin.

What is stored (names inside the store):

  docs/<relative path>        an uploaded document
  docs-manifest.json          which documents were uploaded and which were
                              deleted (so a deleted document that ships with
                              the repo stays deleted after a redeploy)
  logs/<file name>            the current month's log files
  settings.json               settings an admin changed from Telegram
                              (the group mode set with /groupmode)

Stdlib only (the Postgres driver is imported when Postgres is used), so the
tests run without the Telegram stack.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from .analytics import log_name_matches
from .corpus import SUPPORTED_EXTENSIONS
from .docstore import list_documents

log = logging.getLogger("persist")

TABLE = "bot_files"
MANIFEST_NAME = "docs-manifest.json"
SETTINGS_NAME = "settings.json"
DOCS_PREFIX = "docs/"
LOGS_PREFIX = "logs/"

_CREATE_TABLE = f"""CREATE TABLE IF NOT EXISTS {TABLE} (
    name TEXT PRIMARY KEY,
    content BYTEA NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)"""


class StoreError(Exception):
    """A store could not read or write. The message is safe to show an admin."""


def _brief(exc: BaseException) -> str:
    """A short one-line description of an exception (type and first line, 150 chars) that is safe to log."""
    text = str(exc).strip().splitlines()[0][:150] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


# ---- Postgres store -------------------------------------------------------


class PostgresStore:
    """Files as rows of `bot_files` (same table the FAQ bot uses; names are
    prefixed with the namespace, so both bots can share one database)."""

    label = "postgres"

    def __init__(self, url: str, namespace: str, connect: Callable | None = None) -> None:
        """Remember the connection string and the namespace; connect lazily. `connect` is injectable for tests."""
        self._url = url
        self._namespace = namespace
        self._connect = connect  # injectable for tests
        self._ready = False

    def _key(self, name: str) -> str:
        """The row name: namespaced, so several bots can share one table."""
        return f"{self._namespace}/{name}"

    def _open(self):
        """Open a connection (psycopg is imported lazily); failures become StoreError without leaking the connection string."""
        connect = self._connect
        if connect is None:
            try:
                import psycopg
            except ImportError as exc:
                raise StoreError("Postgres storage needs the psycopg package (pip install -r requirements.txt)") from exc

            def connect():
                return psycopg.connect(self._url, connect_timeout=10)

        try:
            return connect()
        except Exception as exc:
            raise StoreError(f"could not connect to Postgres ({type(exc).__name__})") from exc

    def _run(self, work):
        """Run `work(conn)` in a transaction on a fresh connection.

        Creates the table on first use, commits on success, rolls back on error,
        and always closes the connection. All errors surface as StoreError.
        """
        conn = self._open()
        try:
            with conn:  # commits on success, rolls back on error
                if not self._ready:
                    conn.execute(_CREATE_TABLE)
                    self._ready = True
                return work(conn)
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"postgres: {_brief(exc)}") from exc
        finally:
            close = getattr(conn, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass

    def get(self, name: str) -> bytes | None:
        """The stored bytes for `name`, or None."""
        def work(conn):
            """Fetch the row's content for this name."""
            row = conn.execute(f"SELECT content FROM {TABLE} WHERE name = %s", (self._key(name),)).fetchone()
            return bytes(row[0]) if row else None

        return self._run(work)

    def put(self, name: str, data: bytes, message: str = "") -> None:
        """Insert or replace `name` (one upsert, so concurrent writers cannot conflict)."""
        def work(conn):
            """Upsert the row for this name."""
            conn.execute(
                f"INSERT INTO {TABLE} (name, content, updated_at) VALUES (%s, %s, now()) "
                "ON CONFLICT (name) DO UPDATE SET content = EXCLUDED.content, updated_at = now()",
                (self._key(name), data),
            )

        self._run(work)

    def delete(self, name: str) -> None:
        """Remove `name` if present."""
        self._run(lambda conn: conn.execute(f"DELETE FROM {TABLE} WHERE name = %s", (self._key(name),)))

    def list_names(self, prefix: str) -> list[str]:
        """Names that start with `prefix` (e.g. "logs/"), namespace removed."""
        def work(conn):
            """Select the row names under the prefix."""
            rows = conn.execute(
                f"SELECT name FROM {TABLE} WHERE starts_with(name, %s) ORDER BY name", (self._key(prefix),)
            ).fetchall()
            cut = len(self._namespace) + 1
            return [str(r[0])[cut:] for r in rows]

        return self._run(work)

    def close(self) -> None:
        """Nothing to release: each operation opens and closes its own connection."""
        pass


# ---- GitHub store ---------------------------------------------------------


def _http(method: str, url: str, headers: dict, body: bytes | None = None) -> tuple[int, bytes]:
    """Small HTTP helper over urllib: returns (status, body) for any HTTP status; only a network failure raises (as StoreError)."""
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except OSError as exc:
        raise StoreError(f"could not reach GitHub ({type(exc).__name__})") from exc


class GithubStore:
    """Files at <directory>/<name> on `branch` of `repo` ("owner/name"). The
    token needs "Contents: read and write" on that one repository. Every write
    is a commit."""

    label = "github"

    def __init__(
        self,
        repo: str,
        token: str,
        branch: str = "main",
        directory: str = "bot-data/docs-rag",
        api_base: str = "https://api.github.com",
        request: Callable | None = None,  # injectable for tests
    ) -> None:
        """Store the repo, token, branch and folder; `request` is injectable for tests. `_shas` caches file versions."""
        self._repo = repo
        self._branch = branch
        self._dir = directory.strip("/")
        self._api = api_base.rstrip("/")
        self._request = request or _http
        self._token = token
        self._shas: dict[str, str] = {}

    def _url(self, name: str) -> str:
        """Contents-API URL for `name`, with each path segment percent-encoded."""
        parts = [p for p in (self._dir + "/" + name).split("/") if p]
        return f"{self._api}/repos/{self._repo}/contents/" + "/".join(urllib.parse.quote(p, safe="") for p in parts)

    def _headers(self, accept: str) -> dict:
        """Request headers for the GitHub API (token, API version, requested media type)."""
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "telegram-docs-rag-bot",
        }

    def _lookup_sha(self, name: str) -> str | None:
        """The blob sha of the file's current version (needed to update or delete it),
        or None when the file does not exist. Cached after the lookup.
        """
        status, body = self._request(
            "GET", f"{self._url(name)}?ref={urllib.parse.quote(self._branch, safe='')}", self._headers("application/vnd.github+json")
        )
        if status == 404:
            self._shas.pop(name, None)
            return None
        if status != 200:
            raise StoreError(f"GitHub read failed (HTTP {status})")
        try:
            sha = json.loads(body)["sha"]
        except (ValueError, KeyError, TypeError) as exc:
            raise StoreError("GitHub returned an unexpected answer") from exc
        self._shas[name] = sha
        return sha

    def get(self, name: str) -> bytes | None:
        """The file's bytes, or None when it does not exist. Uses the raw media type so files over 1 MB also work."""
        # The raw media type returns the bytes directly, also for files over
        # 1 MB (the JSON form leaves their content empty).
        status, body = self._request(
            "GET", f"{self._url(name)}?ref={urllib.parse.quote(self._branch, safe='')}", self._headers("application/vnd.github.raw+json")
        )
        if status == 404:
            return None
        if status != 200:
            raise StoreError(f"GitHub read failed (HTTP {status})")
        return body

    def _send(self, method: str, name: str, message: str, data: bytes | None, sha: str | None):
        """PUT or DELETE a file through the contents API (content is base64; `sha` required for an update)."""
        payload: dict = {"message": message, "branch": self._branch}
        if data is not None:
            payload["content"] = base64.b64encode(data).decode("ascii")
        if sha:
            payload["sha"] = sha
        headers = {**self._headers("application/vnd.github+json"), "Content-Type": "application/json"}
        return self._request(method, self._url(name), headers, json.dumps(payload).encode("utf-8"))

    def put(self, name: str, data: bytes, message: str = "Update bot data") -> None:
        """Create or update a file (one commit). A stale or missing sha (409/422) is
        looked up once more and the write retried.
        """
        sha = self._shas.get(name)
        if sha is None:
            sha = self._lookup_sha(name)
        status, body = self._send("PUT", name, message, data, sha)
        if status in (409, 422):  # stale or missing sha: look it up once more
            sha = self._lookup_sha(name)
            status, body = self._send("PUT", name, message, data, sha)
        if status not in (200, 201):
            raise StoreError(f"GitHub write failed (HTTP {status})")
        try:
            self._shas[name] = json.loads(body)["content"]["sha"]
        except (ValueError, KeyError, TypeError):
            self._shas.pop(name, None)

    def delete(self, name: str) -> None:
        """Delete a file (one commit); nothing to do if it is already gone."""
        sha = self._lookup_sha(name)
        if sha is None:
            return
        status, _ = self._send("DELETE", name, f"Remove {name}", None, sha)
        if status not in (200, 204):
            raise StoreError(f"GitHub delete failed (HTTP {status})")
        self._shas.pop(name, None)

    def list_names(self, prefix: str) -> list[str]:
        """Files directly inside the folder `prefix` (e.g. "logs/"); an absent folder is empty."""
        folder = prefix.rstrip("/")
        status, body = self._request(
            "GET",
            f"{self._url(folder)}?ref={urllib.parse.quote(self._branch, safe='')}",
            self._headers("application/vnd.github+json"),
        )
        if status == 404:
            return []
        if status != 200:
            raise StoreError(f"GitHub list failed (HTTP {status})")
        try:
            items = json.loads(body)
            return [f"{folder}/{item['name']}" for item in items if item.get("type") == "file"]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise StoreError("GitHub returned an unexpected answer") from exc

    def close(self) -> None:
        """Nothing to release."""
        pass


# ---- Several stores at once ----------------------------------------------


class MultiStore:
    """Several stores used as one: writes go to every store, reads come from the
    first store that has the file. One store being down is tolerated (logged);
    only when all fail does the operation fail.
    """
    def __init__(self, stores: list) -> None:
        """Keep the stores in order; the label joins their labels."""
        self.stores = stores
        self.label = "+".join(s.label for s in stores)

    def get(self, name: str) -> bytes | None:
        """First non-empty answer wins; raises the last error only if no store could answer at all."""
        last: StoreError | None = None
        for store in self.stores:
            try:
                value = store.get(name)
            except StoreError as exc:
                last = exc
                continue
            if value:
                return value
        if last is not None:
            raise last
        return None

    def _all(self, action: str, name: str, *args) -> None:
        """Apply put/delete to every store; raise only if all of them failed, warn if just some did."""
        failed = []
        for store in self.stores:
            try:
                getattr(store, action)(name, *args)
            except StoreError as exc:
                failed.append(f"{store.label}: {exc}")
        if len(failed) == len(self.stores):
            raise StoreError("; ".join(failed))
        if failed:
            log.warning("[persist] partial %s of %s (%s)", action, name, "; ".join(failed))

    def put(self, name: str, data: bytes, message: str = "") -> None:
        """Write to every store."""
        self._all("put", name, data, message)

    def delete(self, name: str) -> None:
        """Delete from every store."""
        self._all("delete", name)

    def _every(self, action: str, name: str, *args) -> None:
        """Apply put/delete to every store; raise when ANY of them failed (for data removal, where one store keeping a copy matters)."""
        failed = []
        for store in self.stores:
            try:
                getattr(store, action)(name, *args)
            except StoreError as exc:
                failed.append(f"{store.label}: {exc}")
        if failed:
            raise StoreError("; ".join(failed))

    def put_all(self, name: str, data: bytes, message: str = "") -> None:
        """Write to every store; fail if any store failed."""
        self._every("put", name, data, message)

    def delete_all(self, name: str) -> None:
        """Delete from every store; fail if any store failed."""
        self._every("delete", name)

    def list_names(self, prefix: str) -> list[str]:
        """Names found in any store; raises only when no store could answer."""
        found: set[str] = set()
        errors = []
        for store in self.stores:
            try:
                found.update(store.list_names(prefix))
            except StoreError as exc:
                errors.append(f"{store.label}: {exc}")
        if errors and len(errors) == len(self.stores):
            raise StoreError("; ".join(errors))
        if errors:
            log.warning("[persist] could not list %s in every store (%s)", prefix, "; ".join(errors))
        return sorted(found)

    def close(self) -> None:
        """Close every store."""
        for store in self.stores:
            store.close()


def _put_strict(store, name: str, data: bytes, message: str = "") -> None:
    """put that fails when any store of a MultiStore failed."""
    (store.put_all if isinstance(store, MultiStore) else store.put)(name, data, message)


def _delete_strict(store, name: str) -> None:
    """delete that fails when any store of a MultiStore failed."""
    (store.delete_all if isinstance(store, MultiStore) else store.delete)(name)


# ---- Mirroring documents and logs -----------------------------------------


def _valid_rel(rel) -> bool:
    """A document path the bot may write: relative, inside DOCS_DIR, supported type."""
    if not isinstance(rel, str) or not rel or len(rel) > 300 or "\\" in rel or rel.startswith("/"):
        return False
    if any(p in ("", ".", "..") or p.startswith((".", "~$")) for p in rel.split("/")):
        return False
    lower = rel.lower()
    return lower.endswith(SUPPORTED_EXTENSIONS) and not lower.endswith(".example.md")


def _write_atomic(path: str, data: bytes) -> None:
    """Write a file so a reader never sees half of it: write to a temp file in
    the same folder, then rename it over the target.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    # Temp name starts with '.', which the document loader ignores.
    fd, tmp = tempfile.mkstemp(prefix=".persist-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _parse_manifest(raw: bytes | None) -> dict:
    """Read the stored document list ({"docs": [...], "deleted": [...]}).
    An unreadable list is an error (not an empty one), so a corrupt file is
    never replaced by a fresh empty list.
    """
    if not raw:
        return {"docs": [], "deleted": []}
    try:
        data = json.loads(raw)
        docs = [d for d in data.get("docs", []) if isinstance(d, str)]
        deleted = [d for d in data.get("deleted", []) if isinstance(d, str)]
    except (ValueError, AttributeError, TypeError) as exc:
        raise StoreError("the stored document list is unreadable") from exc
    return {"docs": docs, "deleted": deleted}


def _dump_manifest(manifest: dict) -> bytes:
    """Serialise the document list for storage."""
    return json.dumps({"version": 1, **manifest}, indent=1, ensure_ascii=False).encode("utf-8")


def _parse_settings(raw: bytes | None) -> dict:
    """Read the stored settings dict; an unreadable copy is an error so it is never silently overwritten."""
    if not raw:
        return {}
    try:
        values = json.loads(raw)["settings"]
    except (ValueError, KeyError, TypeError) as exc:
        raise StoreError("the stored settings are unreadable") from exc
    if not isinstance(values, dict):
        raise StoreError("the stored settings are unreadable")
    return values


class Persistence:
    """Mirrors uploaded/deleted documents (immediately) and logs (batched).

    All methods are synchronous and blocking: call them from a thread
    (asyncio.to_thread) in the bot.
    """

    def __init__(
        self,
        store,
        docs_dir: str,
        log_files: Callable[[], list[str]] = lambda: [],
        flush_seconds: float = 60.0,
        timer_factory: Callable = threading.Timer,
        warn: Callable[[str], None] = log.warning,
    ) -> None:
        """Mirror documents and logs to `store`.

        Logs are saved in batches every `flush_seconds`. `timer_factory` and
        `warn` are injectable for tests.
        """
        self.store = store
        self.docs_dir = docs_dir
        self.logs_enabled = True
        self._log_files = log_files
        self._flush_seconds = flush_seconds
        self._timer_factory = timer_factory
        self._warn = warn
        self._manifest: dict | None = None
        self._lock = threading.RLock()  # document list changes
        self._log_lock = threading.Lock()  # dirty set + timer
        self._flush_lock = threading.Lock()  # one flush at a time
        self._dirty: set[str] = set()
        self._timer = None
        self._closed = False

    # -- manifest --

    def _ensure_manifest(self) -> dict:
        """The stored document list. Raises StoreError when it cannot be read:
        writing a fresh list then would erase the stored one."""
        with self._lock:
            if self._manifest is None:
                self._manifest = _parse_manifest(self.store.get(MANIFEST_NAME))
            return self._manifest

    # -- start-up --

    def restore(self) -> dict:
        """Bring stored documents and logs back onto the disk. Never raises:
        problems are logged and the bot starts from what is on disk."""
        summary = {"docs": 0, "removed": 0, "logs": 0}
        try:
            manifest = self._ensure_manifest()
        except StoreError as exc:
            self._warn(f"[persist] could not read the stored document list: {exc}")
            manifest = None
        if manifest:
            for rel in manifest["docs"]:
                if not _valid_rel(rel):
                    self._warn(f"[persist] ignoring stored document with an unsafe name: {rel!r}")
                    continue
                try:
                    data = self.store.get(DOCS_PREFIX + rel)
                    if data:
                        _write_atomic(os.path.join(self.docs_dir, rel), data)
                        summary["docs"] += 1
                except (StoreError, OSError) as exc:
                    self._warn(f"[persist] could not restore {rel}: {exc}")
            for rel in manifest["deleted"]:
                path = os.path.join(self.docs_dir, rel)
                # Never remove the last document: the bot needs one to answer from.
                if _valid_rel(rel) and os.path.isfile(path) and len(list_documents(self.docs_dir)) > 1:
                    try:
                        os.unlink(path)
                        summary["removed"] += 1
                    except OSError as exc:
                        self._warn(f"[persist] could not remove {rel}: {exc}")
        if self.logs_enabled:
            for path in self._log_files():
                try:
                    data = self.store.get(LOGS_PREFIX + os.path.basename(path))
                    # Keep a local file that is already longer (a restart that
                    # kept the disk): the stored copy is then older.
                    if data and (not os.path.exists(path) or os.path.getsize(path) < len(data)):
                        _write_atomic(path, data)
                        os.chmod(path, 0o600)  # logs hold users' raw questions
                        summary["logs"] += 1
                except (StoreError, OSError) as exc:
                    self._warn(f"[persist] could not restore {os.path.basename(path)}: {exc}")
        return summary

    # -- documents --

    def save_doc(self, rel: str) -> None:
        """Store an uploaded document. Raises StoreError when the store refuses."""
        if not _valid_rel(rel):
            raise StoreError("that file name cannot be stored")
        try:
            with open(os.path.join(self.docs_dir, rel), "rb") as f:
                data = f.read()
        except OSError as exc:
            raise StoreError(f"could not read the saved file ({type(exc).__name__})") from exc
        with self._lock:
            manifest = self._ensure_manifest()
            self.store.put(DOCS_PREFIX + rel, data, f"Update document {rel}")
            updated = {
                "docs": sorted(set(manifest["docs"]) | {rel}),
                "deleted": [d for d in manifest["deleted"] if d != rel],
            }
            self.store.put(MANIFEST_NAME, _dump_manifest(updated), "Update document list")
            self._manifest = updated

    def delete_doc(self, rel: str) -> None:
        """Record a deletion (also for a document that ships with the repo)."""
        if not _valid_rel(rel):
            raise StoreError("that file name cannot be stored")
        with self._lock:
            manifest = self._ensure_manifest()
            updated = {
                "docs": [d for d in manifest["docs"] if d != rel],
                "deleted": sorted(set(manifest["deleted"]) | {rel}),
            }
            self.store.put(MANIFEST_NAME, _dump_manifest(updated), "Update document list")
            self._manifest = updated
            try:
                self.store.delete(DOCS_PREFIX + rel)
            except StoreError as exc:  # the list is authoritative; an orphan copy is harmless
                self._warn(f"[persist] could not remove the stored copy of {rel}: {exc}")

    def wipe_docs(self) -> list[str]:
        """Forget every stored document and the deleted-list (the documents that
        ship with the repo are then used again after a redeploy).

        The document list is cleared first (it is what start-up trusts), then
        the stored copies are removed. Raises StoreError when the list cannot
        be cleared; returns the names of copies that could not be removed.
        """
        with self._lock:
            manifest = self._ensure_manifest()
            empty = {"docs": [], "deleted": []}
            _put_strict(self.store, MANIFEST_NAME, _dump_manifest(empty), "Reset document list")
            self._manifest = empty
            names = {DOCS_PREFIX + rel for rel in manifest["docs"]}
            failed: list[str] = []
            try:
                names.update(n for n in self.store.list_names(DOCS_PREFIX) if _valid_rel(n[len(DOCS_PREFIX):]))
            except StoreError as exc:
                failed.append(f"(could not list stored documents: {exc})")
            for name in sorted(names):
                try:
                    _delete_strict(self.store, name)
                except StoreError as exc:
                    failed.append(f"{name[len(DOCS_PREFIX):]} ({exc})")
            return failed

    # -- settings --

    def load_settings(self) -> dict:
        """Settings an admin changed from Telegram. Never raises: an unreadable
        store is logged and the bot keeps its configured values."""
        try:
            return _parse_settings(self.store.get(SETTINGS_NAME))
        except StoreError as exc:
            self._warn(f"[persist] could not read the stored settings: {exc}")
            return {}

    def save_settings(self, updates: dict) -> None:
        """Merge `updates` into the stored settings (a None value removes a
        key). Raises StoreError when the store refuses; an unreadable stored
        copy is never overwritten."""
        with self._lock:
            current = _parse_settings(self.store.get(SETTINGS_NAME))
            for key, value in updates.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
            data = json.dumps({"version": 1, "settings": current}, indent=1, ensure_ascii=False)
            self.store.put(SETTINGS_NAME, data.encode("utf-8"), "Update bot settings")

    # -- logs --

    def _schedule_locked(self) -> None:
        """Start the flush timer if none is running (the caller holds the log lock)."""
        if self._timer is None and not self._closed:
            timer = self._timer_factory(self._flush_seconds, self._on_timer)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def mark_log(self, path: str) -> None:
        """A log line was appended: save the file soon (batched)."""
        if self._closed:
            return
        with self._log_lock:
            self._dirty.add(path)
            self._schedule_locked()

    def _on_timer(self) -> None:
        """Timer callback: clear the timer, then flush."""
        with self._log_lock:
            self._timer = None
        self.flush()

    def flush(self) -> None:
        """Save every log file that changed since the last flush.

        A file that cannot be saved stays marked as changed and a retry is
        scheduled, so a store outage delays logs instead of losing them.
        """
        with self._flush_lock:
            with self._log_lock:
                paths = sorted(self._dirty)
                self._dirty.clear()
            failed: list[str] = []
            for path in paths:
                try:
                    if not os.path.exists(path):
                        continue
                    with open(path, "rb") as f:
                        data = f.read()
                    self.store.put(LOGS_PREFIX + os.path.basename(path), data, "Sync bot logs")
                except (StoreError, OSError) as exc:
                    failed.append(path)
                    self._warn(f"[persist] could not save {os.path.basename(path)}: {exc}")
            if failed:
                with self._log_lock:
                    self._dirty.update(failed)
                    self._schedule_locked()  # retry later

    def wipe_logs(self, bases: list[str]) -> tuple[int, list[str]]:
        """Drop unsaved log lines and delete the stored copies of the monthly log
        files of `bases` (any month). Returns (copies removed, names that could not
        be removed). Raises StoreError when the stored logs cannot be listed.

        Holds the flush lock, so a flush in progress cannot save a file back
        while it is being deleted.
        """
        with self._flush_lock:
            with self._log_lock:
                self._dirty.clear()
            names = [
                n for n in self.store.list_names(LOGS_PREFIX)
                if any(log_name_matches(base, os.path.basename(n)) for base in bases)
            ]
            removed, failed = 0, []
            for name in names:
                try:
                    _delete_strict(self.store, name)
                    removed += 1
                except StoreError as exc:
                    failed.append(f"{os.path.basename(name)} ({exc})")
            return removed, failed

    def close(self) -> None:
        """Final flush (call on shutdown)."""
        with self._log_lock:
            self._closed = True
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        self.flush()
        try:
            self.store.close()
        except Exception:
            pass


def build_persistence(config, log_files: Callable[[], list[str]]) -> Persistence | None:
    """Create the Persistence described by config.persist (None when off)."""
    p = config.persist
    if not p.backends:
        return None
    stores = []
    for name in p.backends:
        if name == "postgres":
            stores.append(PostgresStore(p.database_url, p.namespace))
        else:
            stores.append(GithubStore(p.github_repo, p.github_token, p.github_branch, p.github_path))
    store = stores[0] if len(stores) == 1 else MultiStore(stores)
    persistence = Persistence(
        store, config.docs_dir, log_files=log_files, flush_seconds=p.flush_seconds
    )
    persistence.logs_enabled = p.logs
    # The access list (Telegram ids) is kept in Postgres only, never in a GitHub repo.
    persistence.access_store = next((s for s in stores if isinstance(s, PostgresStore)), None)
    return persistence
