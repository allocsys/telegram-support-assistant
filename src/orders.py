"""Order status lookup by order number (stdlib only).

A customer who types an order number ("where is order ORD-1001?") gets its
status from the shop's own data. The data comes from an adapter, chosen with
ORDER_SOURCE:

  - a .json file   {"ORD-1001": {"status": "Shipped", "eta": "2026-12-09"}}
  - a .csv file    header row with order_id and status (more columns are optional)
  - an http(s) URL with {id} in it, e.g. https://shop.example/api/orders/{id}
    (ORDER_API_TOKEN is sent as a Bearer token when set)

Only status, dates, carrier and tracking are ever shown. Names, addresses and
phone numbers are never read, even if the data has them, so a stranger who
guesses a number learns very little. Lookups are limited per person (see main.py).
Every adapter answers within ORDER_TIMEOUT seconds (default 2.5), so a reply
stays under the 3 s the brief asks for; a slow or broken source gives a polite
"cannot check right now" instead of a hang.
"""
from __future__ import annotations

import csv
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

DEFAULT_TIMEOUT = 2.5
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024

# Words that make a number an order number ("order 4821", "my parcel 4821").
_WORDS = r"(?:order|purchase|shipment|parcel|package|tracking|booking|invoice)"
# "order #4821", "order no. ORD-1001", "ORD-1001 status", "#4821".
_KEYED = re.compile(rf"\b{_WORDS}\b[\s:#.\-]*(?:no\.?|number|num|id)?[\s:#.\-]*([A-Za-z]{{0,5}}-?\d{{3,12}})\b", re.I)
_PREFIXED = re.compile(r"(?<![\w-])([A-Za-z]{2,5}-\d{3,12})(?![\w-])")
_HASH = re.compile(r"(?<!\w)#([A-Za-z]{0,5}-?\d{3,12})\b")

# Fields we read from the source, with the names shops commonly use for them.
_FIELD_NAMES = {
    "status": ("status", "order_status", "state"),
    "eta": ("eta", "expected_delivery", "delivery_date", "estimated_delivery"),
    "delivered": ("delivered", "delivered_at", "delivered_on"),
    "carrier": ("carrier", "courier", "shipping_carrier"),
    "tracking": ("tracking", "tracking_number", "tracking_id", "tracking_url"),
}


class OrderLookupError(Exception):
    """The order source could not be read (timeout, bad data, HTTP error)."""


@dataclass
class OrderInfo:
    """What the bot may tell about one order."""

    order_id: str
    status: str
    fields: dict[str, str] = field(default_factory=dict)


def find_order_number(text: str) -> str | None:
    """The order number in a message, or None. Needs a hint: a word such as
    "order" or "parcel" before it, a "#", or a letters-dash-digits id like ORD-1001."""
    if not text:
        return None
    for pattern in (_KEYED, _HASH, _PREFIXED):
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return None


def mask_order_number(text: str, order_id: str | None) -> str:
    """The message with the order number hidden, for the question log."""
    if not order_id:
        return text
    return re.sub(re.escape(order_id), "<order>", text, flags=re.I)


def _norm(order_id: str) -> str:
    return re.sub(r"[\s#]", "", str(order_id)).upper()


def _pick(record: dict, names: tuple[str, ...]) -> str:
    lowered = {str(k).strip().lower(): v for k, v in record.items()}
    for name in names:
        value = lowered.get(name)
        if value not in (None, "") and not isinstance(value, (dict, list)):
            return str(value).strip()[:200]
    return ""


def to_info(order_id: str, record) -> OrderInfo | None:
    """Turn a source record into an OrderInfo; None when it has no status."""
    if isinstance(record, str):
        record = {"status": record}
    if not isinstance(record, dict):
        return None
    status = _pick(record, _FIELD_NAMES["status"])
    if not status:
        return None
    extra = {key: _pick(record, names) for key, names in _FIELD_NAMES.items() if key != "status"}
    return OrderInfo(order_id=order_id, status=status, fields={k: v for k, v in extra.items() if v})


def format_order(info: OrderInfo) -> str:
    """The reply text for one order."""
    lines = [f"Order {info.order_id}: {info.status}"]
    f = info.fields
    if f.get("delivered"):
        lines.append(f"Delivered: {f['delivered']}")
    if f.get("eta"):
        lines.append(f"Expected: {f['eta']}")
    if f.get("carrier"):
        lines.append(f"Carrier: {f['carrier']}")
    if f.get("tracking"):
        lines.append(f"Tracking: {f['tracking']}")
    return "\n".join(lines)


class FileAdapter:
    """Orders from a local .json or .csv file, re-read when the file changes."""

    def __init__(self, path: str):
        self.path = path
        self._stamp: tuple[float, int] | None = None
        self._records: dict[str, object] = {}

    def _load(self) -> dict[str, object]:
        try:
            stat = os.stat(self.path)
        except OSError as exc:
            raise OrderLookupError(f"cannot read {self.path}: {exc}") from exc
        stamp = (stat.st_mtime, stat.st_size)
        if stamp == self._stamp:
            return self._records
        if stat.st_size > MAX_FILE_BYTES:
            raise OrderLookupError("the order file is too large")
        try:
            if self.path.lower().endswith(".csv"):
                with open(self.path, newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                records = {}
                for row in rows:
                    key = _pick(row, ("order_id", "order", "id", "order_number"))
                    if key:
                        records[_norm(key)] = row
            else:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):  # [{"order_id": "...", "status": "..."}]
                    data = {_pick(r, ("order_id", "order", "id", "order_number")): r for r in data if isinstance(r, dict)}
                if not isinstance(data, dict):
                    raise OrderLookupError("the order file must hold an object or a list")
                records = {_norm(k): v for k, v in data.items() if k}
        except (OSError, ValueError, csv.Error) as exc:
            raise OrderLookupError(f"cannot parse {self.path}: {exc}") from exc
        self._stamp, self._records = stamp, records
        return records

    def lookup(self, order_id: str) -> OrderInfo | None:
        record = self._load().get(_norm(order_id))
        return to_info(_norm(order_id), record) if record is not None else None


class RestAdapter:
    """Orders from an HTTP API: GET the URL with {id} filled in, read JSON."""

    def __init__(self, url_template: str, token: str = "", timeout: float = DEFAULT_TIMEOUT):
        if "{id}" not in url_template:
            raise ValueError("ORDER_SOURCE as a URL must contain {id}")
        self.url_template = url_template
        self.token = token
        self.timeout = timeout

    def lookup(self, order_id: str) -> OrderInfo | None:
        url = self.url_template.replace("{id}", urllib.parse.quote(_norm(order_id), safe=""))
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "support-bot"})
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 (http/https only, checked in build_adapter)
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            raise OrderLookupError(f"the order API answered HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OrderLookupError(f"the order API is not reachable: {exc}") from exc
        if len(body) > MAX_RESPONSE_BYTES:
            raise OrderLookupError("the order API answer is too large")
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError as exc:
            raise OrderLookupError("the order API did not return JSON") from exc
        if isinstance(data, dict) and isinstance(data.get("order"), dict):  # {"order": {...}} wrapper
            data = data["order"]
        return to_info(_norm(order_id), data)


def build_adapter(source: str, token: str = "", timeout: float = DEFAULT_TIMEOUT):
    """The adapter for ORDER_SOURCE, or None when it is empty. A bad value raises ValueError at start-up."""
    source = (source or "").strip()
    if not source:
        return None
    if source.lower().startswith(("http://", "https://")):
        return RestAdapter(source, token, timeout)
    if "://" in source:
        raise ValueError("ORDER_SOURCE must be a .json/.csv file or an http(s) URL with {id}")
    if not source.lower().endswith((".json", ".csv")):
        raise ValueError("ORDER_SOURCE file must end in .json or .csv")
    return FileAdapter(source)
