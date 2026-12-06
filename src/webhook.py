"""Run mode: long polling (default) or webhook.

BOT_MODE=polling (default) is the original behaviour: the bot keeps a process
running and asks Telegram for updates. It needs an always-on host, such as a
Render background worker.

BOT_MODE=webhook lets Telegram call the bot instead. That suits a host that
sleeps when idle, such as a free Render web service: the first message after a
quiet spell wakes the service (about a minute) and is delivered once it is up.

Only the standard library is used here so the logic can be tested without
Telegram installed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping

MODES = ("polling", "webhook")


@dataclass(frozen=True)
class WebhookSettings:
    listen: str
    port: int
    url_path: str
    webhook_url: str
    secret_token: str
    drop_pending: bool


def bot_mode(env: Mapping[str, str]) -> str:
    """BOT_MODE: "polling" (default) or "webhook". Anything else is a configuration error."""
    raw = (env.get("BOT_MODE") or "").strip().lower()
    if not raw:
        return "polling"
    if raw not in MODES:
        raise ValueError(f"BOT_MODE must be one of {', '.join(MODES)}, got {raw!r}")
    return raw


def _digest(bot_token: str, label: str) -> str:
    return hashlib.sha256(f"{label}:{bot_token}".encode()).hexdigest()


def webhook_settings(env: Mapping[str, str], bot_token: str) -> WebhookSettings:
    """Webhook settings from the environment.

    The public base URL is WEBHOOK_URL, or RENDER_EXTERNAL_URL (set by Render on
    web services). The URL path and the secret header Telegram sends are derived
    from BOT_TOKEN, so no extra secrets are needed; WEBHOOK_SECRET overrides the
    header value (letters, digits, "_" and "-", up to 256 characters).
    """
    base = (env.get("WEBHOOK_URL") or env.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    if not base:
        raise ValueError("BOT_MODE=webhook needs WEBHOOK_URL (or RENDER_EXTERNAL_URL on Render).")
    if not base.startswith("https://"):
        raise ValueError("WEBHOOK_URL must start with https:// (Telegram only calls HTTPS webhooks).")
    try:
        port = int((env.get("PORT") or "10000").strip())
    except ValueError:
        raise ValueError("PORT must be a number.")
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")
    path = (env.get("WEBHOOK_PATH") or "").strip().strip("/") or _digest(bot_token, "path")[:32]
    secret = (env.get("WEBHOOK_SECRET") or "").strip() or _digest(bot_token, "secret")[:48]
    if not secret.replace("_", "").replace("-", "").isalnum() or len(secret) > 256:
        raise ValueError("WEBHOOK_SECRET may only contain letters, digits, '_' and '-' (max 256).")
    # Telegram keeps updates it could not deliver while the service slept; dropping
    # them on start-up would throw away the very message that woke it.
    drop = (env.get("WEBHOOK_DROP_PENDING") or "").strip().lower() in ("1", "true", "yes", "on")
    return WebhookSettings(
        listen="0.0.0.0",
        port=port,
        url_path=path,
        webhook_url=f"{base}/{path}",
        secret_token=secret,
        drop_pending=drop,
    )
