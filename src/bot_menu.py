"""Telegram's built-in bot menu.

Sets the "/" command list next to the message box and the "What can this
bot do?" intro shown above the Start button in a new chat. Runs on every
startup; a failure is logged, never fatal. Admins (ADMIN_IDS) also see the
admin commands; everyone else doesn't. Stdlib only (telegram is imported
lazily), so it is testable without the bot dependencies.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Iterable

log = logging.getLogger("faq-bot")

PUBLIC_COMMANDS = [
    ("start", "Start / main menu"),
    ("menu", "Show the menu"),
    ("help", "How to ask a question"),
]
# Admin tools (reload, stats, documents, upload, group mode) live under the
# 🛠 Admin button; the slash commands still work when typed but are no longer
# listed. Pass admin_commands to list some again.
ADMIN_COMMANDS: list[tuple[str, str]] = []

# Telegram limits: description 512 chars, short description 120 chars.
DESCRIPTION = "\n".join(
    [
        "I answer questions from our documents and guides.",
        "",
        "• Answers come only from the documents",
        "• Tap a popular question or type your own",
        "• If the answer isn't there, I say \"I don't know\"",
        "",
        "Press Start to begin.",
    ]
)
SHORT_DESCRIPTION = "Answers your questions from our documents and guides."


async def setup_bot_menu(
    bot: Any,
    admin_ids: Iterable[Any] = (),
    scope_for: Callable[[int], Any] | None = None,
    description: str = "",
    short_description: str = "",
) -> list[str]:
    """Set commands + descriptions. Returns the names of steps that failed.

    Empty description / short_description (BOT_DESCRIPTION /
    BOT_SHORT_DESCRIPTION unset) -> the built-in defaults above.
    """
    description = description or DESCRIPTION
    short_description = short_description or SHORT_DESCRIPTION
    # Client-edited texts can run over Telegram's limits: cut them, and say
    # so, instead of failing.
    if len(description) > 512:
        log.warning("bot menu: BOT_DESCRIPTION is %d chars, Telegram allows 512 — the rest is cut off", len(description))
    if len(short_description) > 120:
        log.warning(
            "bot menu: BOT_SHORT_DESCRIPTION is %d chars, Telegram allows 120 — the rest is cut off",
            len(short_description),
        )
    if scope_for is None:
        from telegram import BotCommandScopeChat

        scope_for = BotCommandScopeChat
    failed: list[str] = []

    async def step(name: str, call: Callable[[], Any]) -> None:
        """Run one Telegram setup call; a failure is logged and recorded, never raised."""
        try:
            await call()
        except Exception as exc:  # never block startup on this
            failed.append(name)
            log.warning("bot menu: %s failed: %s", name, exc)

    await step("commands", lambda: bot.set_my_commands(PUBLIC_COMMANDS))
    for uid in sorted(admin_ids, key=str):
        scope = scope_for(int(uid))
        if ADMIN_COMMANDS:
            # Per-chat scope: only this admin sees the admin commands.
            await step(
                "admin commands",
                lambda scope=scope: bot.set_my_commands(PUBLIC_COMMANDS + ADMIN_COMMANDS, scope=scope),
            )
        else:
            # Drop a per-chat list saved by an older version, so the admin sees the public list.
            await step("admin commands", lambda scope=scope: bot.delete_my_commands(scope=scope))
    await step("description", lambda: bot.set_my_description(description[:512]))
    await step("short description", lambda: bot.set_my_short_description(short_description[:120]))
    return failed
