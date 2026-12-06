"""AI Telegram FAQ Chatbot — entry point.

Answers questions from the client's documents (PDFs/guides in DOCS_DIR)
and says "I don't know" (UNKNOWN_REPLY) when the answer isn't there.
No human hand-off, no tickets, plain text only.

Run:  cp .env.example .env  (fill BOT_TOKEN, GEMINI_API_KEYS and/or OPENAI_API_KEY)
       python -m venv .venv && source .venv/bin/activate
       pip install -r requirements.txt
       python main.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, InlineQueryResultArticle, InputTextMessageContent, Update
from telegram.constants import UpdateType
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ApplicationHandlerStop,
    InlineQueryHandler,
    MessageHandler,
    TypeHandler,
    filters,
)

from src.access import Access, AccessBackend, is_owner, name_of
from src.access_flow import handle as access_screen
from src.adminlog import export_csv, format_log, recent_chats, recent_questions
from src.analytics import current_log_files, get_stats, log_feedback, log_question, set_append_hook
from src.bot_menu import setup_bot_menu
from src.buttons import (
    MAX_QUESTIONS,
    admin_menu,
    answer_buttons,
    back_rows,
    clamp_page,
    delete_confirm,
    delete_menu,
    feedback_buttons,
    group_mode_buttons,
    main_menu,
    page_of,
    parse_callback,
    question_page,
)
from src.commands import (
    DailyCap,
    RateLimiter,
    format_stats,
    is_addressed_to_bot,
    is_open_group_message,
    is_admin,
    strip_mention,
)
from src.config import DEFAULT_GROUP_MODE, GROUP_MODES, Config, load_config
from src.orders import OrderLookupError, build_adapter, find_order_number, format_order, mask_order_number
from src.handoff import HandoffStore, format_escalation_stats, get_escalation_stats, log_escalation, staff_header
from src.docstore import (
    MAX_UPLOAD_BYTES,
    DocStoreError,
    NoTextError,
    delete_document,
    format_size,
    list_documents,
    restore_document,
    rollback_upload,
    safe_filename,
    save_upload,
    validate_upload,
)
from src.memory import ConversationMemory, conversation_key
from src.ocr import OcrError, ocr_pdf_to_text_file
from src.persist import build_persistence
from src.rag import FAQBot
from src.retrieval import search_chunks
from src.screens import ScreenCache
from src.sender import send_reply
from src.webhook import bot_mode, webhook_settings
from src.wipe import (
    CATEGORIES as DELETE_CATEGORIES,
    CONFIRM_SECONDS,
    CONFIRM_TEXT,
    WipeError,
    delete_log_files,
    reset_documents,
    snapshot_documents,
)
from src.working import remove_note, send_queued_note, start_typing, stop_typing, topic_thread_id

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
)
# httpx logs every request URL at INFO, and Telegram's URL contains the bot
# token, so keep those lines out of the logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("faq-bot")

# One question per user per 5 s, plus 50 questions per user per day, so
# one user can't burn the OpenAI key.
RATE_LIMIT_SECONDS = 5.0
DAILY_LIMIT = 50
# Questions longer than this are refused with a polite note (Telegram
# already caps messages at 4096 chars; a 4k question is mostly noise).
MAX_QUESTION_CHARS = 2000
# Telegram's default update list leaves out only chat_member and the reaction
# updates, none of which this bot uses. Naming the list makes sure the
# guest_message updates of guest chat mode (Bot API 10.0) are always requested.
ALLOWED_UPDATES = [
    kind
    for kind in Update.ALL_TYPES
    if kind not in (UpdateType.CHAT_MEMBER, UpdateType.MESSAGE_REACTION, UpdateType.MESSAGE_REACTION_COUNT)
]
GUEST_HINT = "Ask me a question after my @name and I'll answer from the documents."
# A guest answer can take 15-40 s (slow LLM), so the bot first posts one of these
# right away and then edits it into the real answer. GUEST_PLACEHOLDER=off in
# the environment turns this off (single answer message, as before).
GUEST_PLACEHOLDERS = (
    "\U0001F4AD Thinking\u2026",
    "\U0001F50E Looking through the documents\u2026",
    "\U0001F914 Mulling it over\u2026",
)
GUEST_EDIT_RETRY_DELAY = 1.0  # seconds before the one retry of a failed edit
START_TEXT = (
    "Hi! Ask me anything about our services and I'll answer from our "
    "documents. If I don't know, I'll say so."
)
HELP_TEXT = "Just type your question and I'll answer from the documents. Or tap \"Popular questions\" to pick one."
NO_QUESTIONS_TEXT = "I have no question list for these documents — just type your question."
ADMIN_TEXT = "Admin tools:"
DELETE_TEXT = "Delete data (owner only). Pick what to delete; you will be asked to confirm."
UPLOAD_TEXT = (
    "Send me a PDF, Word, Markdown or text file in this chat and I'll add it "
    "(or replace the document with the same name). /deldoc name removes one."
)
TOO_FAST_TEXT = "One moment — please wait a few seconds between questions."
LONG_ANSWER_TEXT = "The answer is long, so it follows below."
STALE_LIST_TEXT = "That list is out of date — send /start again."

_REPO_ROOT = Path(__file__).resolve().parent


def _resolve_paths(config: Config) -> None:
    """Resolve relative paths against the repo root, not the working dir."""
    for attr in ("docs_dir", "questions_log", "unanswered_log", "feedback_log", "escalation_log", "chroma_dir"):
        value = getattr(config, attr)
        if value and not Path(value).is_absolute():
            setattr(config, attr, str(_REPO_ROOT / value))
    source = config.order_source
    if source and "://" not in source and not Path(source).is_absolute():
        config.order_source = str(_REPO_ROOT / source)


def _bot_data(context: ContextTypes.DEFAULT_TYPE) -> tuple[Config, FAQBot, RateLimiter, DailyCap]:
    """The shared objects every handler needs, in one tuple:
    (config, faq_bot, per-user rate limiter, per-user daily cap). They are put
    into application.bot_data by create_application().
    """
    return (
        context.application.bot_data["config"],
        context.application.bot_data["faq_bot"],
        context.application.bot_data["rate_limiter"],
        context.application.bot_data["daily_cap"],
    )


def _markup(rows) -> InlineKeyboardMarkup:
    """Turn rows of (label, callback_data) pairs into Telegram inline-keyboard markup."""
    return InlineKeyboardMarkup([[InlineKeyboardButton(text, callback_data=data) for text, data in row] for row in rows])


def _menu_for(update: Update, config: Config, faq_bot: FAQBot) -> InlineKeyboardMarkup:
    """The /start and /help button menu; the admin row is shown only to admins."""
    user_id = update.effective_user.id if update.effective_user else None
    return _markup(
        main_menu(
            admin=is_admin(config.admin_ids, user_id),
            owner=is_owner(config, user_id),
            has_questions=bool(faq_bot.question_list(1)),
        )
    )


async def _safe_reply(update: Update, text: str, reply_markup=None) -> None:
    """Reply to the update's message and never raise.

    A user who blocked the bot (or a chat that is gone) makes reply_text fail;
    that must not turn into an unhandled error, so it is logged instead.
    """
    message = update.effective_message
    if message is None:
        return
    try:
        await (message.reply_text(text, reply_markup=reply_markup) if reply_markup else message.reply_text(text))
    except Exception as exc:  # user may have blocked the bot
        log.warning("reply failed: %s", exc)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: greeting, a few sample questions taken from the documents, and the menu."""
    config, faq_bot, _, _ = _bot_data(context)
    await _safe_reply(update, START_TEXT + faq_bot.sample_questions(), _menu_for(update, config, faq_bot))


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/help: how to ask, plus the admin commands (shown to everyone, but only admins can use them)."""
    config, faq_bot, _, _ = _bot_data(context)
    await _safe_reply(
        update,
        "Ask me anything about our services and I'll answer from the "
        "documents.\nAdmins: send a PDF/Word/text file to add or replace a "
        "document, /docs (list), /deldoc name (delete), /reload (re-read "
        "the documents), /stats (answered/unanswered counts), /groupmode "
        "(who I answer in groups). All of these are also under 🛠 Admin in /menu.",
        _menu_for(update, config, faq_bot),
    )


def _clear_memory(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Forget every user's last exchange (used after documents change, because remembered context may be stale)."""
    memory = context.application.bot_data.get("memory")
    if memory is not None:
        memory.clear()


async def reload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/reload (admins): re-read the documents and rebuild the index.

    If the reload fails the previous index stays in use, so a bad file cannot
    take the bot down. Follow-up memory is cleared after a successful reload.
    """
    config, faq_bot, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can reload the documents.")
        return
    try:
        count = faq_bot.reload()
    except Exception as exc:  # keep the old index on a bad reload
        await _safe_reply(update, f"Could not reload documents: {exc}")
        return
    _clear_memory(context)  # remembered answers may be stale now
    _invalidate_screens(context)
    await _safe_reply(update, f"Documents reloaded: {count} chunks indexed.")


def _docs_lock(context: ContextTypes.DEFAULT_TYPE) -> asyncio.Lock:
    """One document change at a time (upload / delete / reload)."""
    return context.application.bot_data["docs_lock"]


def _exclude(config: Config) -> tuple[str, ...]:
    """Paths inside the documents folder that are not documents (the Chroma index directory)."""
    return (config.chroma_dir,)


def _docs_text(config: Config) -> str:
    """The document list shown by /docs and the admin Documents button."""
    docs = list_documents(config.docs_dir, _exclude(config))
    if not docs:
        return "No documents yet. Send me a PDF, Word, Markdown or text file."
    lines = [f"{len(docs)} document(s):"] + [f"• {rel} ({format_size(size)})" for rel, size in docs]
    lines.append("\nSend a file to add or replace one; /deldoc name removes one.")
    return "\n".join(lines)


async def _persist_call(context: ContextTypes.DEFAULT_TYPE, method: str, rel: str) -> str:
    """Mirror a document change to durable storage (when it is on). Returns
    "" or a warning for the admin: the change is live either way, but without
    storage it is lost on the next redeploy."""
    persistence = context.application.bot_data.get("persistence")
    if persistence is None:
        return ""
    try:
        await asyncio.to_thread(getattr(persistence, method), rel)
    except Exception as exc:
        log.warning("could not store %s (%s): %s", rel, method, exc)
        return f"\n\n⚠️ The change is live, but I could not save it to durable storage ({exc}); it may be lost on the next redeploy."
    return ""


async def docs_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/docs (admins): list the stored documents with their sizes."""
    config, _, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can manage the documents.")
        return
    await _safe_reply(update, _docs_text(config))


async def deldoc_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/deldoc <name> (admins): delete one document and rebuild the index.

    Runs under the documents lock, so it cannot overlap an upload or a reload.
    If the rebuild fails after the file was removed, the file is put back so
    the files on disk always match the index the bot is still serving.
    """
    config, faq_bot, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can manage the documents.")
        return
    wanted = " ".join(context.args or [])
    async with _docs_lock(context):
        try:
            rel, data = delete_document(config.docs_dir, wanted, _exclude(config))
        except DocStoreError as exc:
            await _safe_reply(update, str(exc))
            return
        try:
            count = faq_bot.reload()
        except Exception as exc:  # put the file back: the index is still the old one
            try:
                restore_document(config.docs_dir, rel, data)
            except Exception:
                pass
            await _safe_reply(update, f"Could not reload after deleting, so I kept the file: {exc}")
            return
        storage_warning = await _persist_call(context, "delete_doc", rel)
        _clear_memory(context)  # remembered answers may be stale now
        _invalidate_screens(context)
    await _safe_reply(update, f"Deleted {rel}. {count} chunks indexed.{storage_warning}")


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A file sent in a private chat: admins add/replace a document with it;
    everyone else gets the usual 'send text' hint."""
    config, faq_bot, _, _ = _bot_data(context)
    message = update.effective_message
    doc = message.document if message else None
    if doc is None:
        return
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await on_non_text(update, context)
        return
    try:
        name = safe_filename(doc.file_name)
    except DocStoreError as exc:
        await _safe_reply(update, str(exc))
        return
    if doc.file_size and doc.file_size > MAX_UPLOAD_BYTES:
        await _safe_reply(update, f"The file is too large (limit {format_size(MAX_UPLOAD_BYTES)}).")
        return
    async with _docs_lock(context):
        ocr_note = ""
        tmp_dir = tempfile.mkdtemp(prefix="upload-")
        tmp_path = os.path.join(tmp_dir, name)
        try:
            tg_file = await context.bot.get_file(doc.file_id)
            await tg_file.download_to_drive(tmp_path)
            try:
                sections = await asyncio.to_thread(validate_upload, tmp_path, name)
            except NoTextError:
                # A scanned PDF has no text layer: read it with Gemini (needs a
                # key and OCR_MAX_PAGES > 0), otherwise refuse as before.
                chat = faq_bot.cascade_chat
                if not name.lower().endswith(".pdf") or chat is None or config.ocr_max_pages <= 0:
                    raise
                await _safe_reply(
                    update,
                    "That PDF has no text layer (it looks scanned). Reading it with OCR; this can take a minute or two.",
                )
                name = await asyncio.to_thread(
                    ocr_pdf_to_text_file, tmp_path, tmp_dir, name, chat, max_pages=config.ocr_max_pages
                )
                tmp_path = os.path.join(tmp_dir, name)
                sections = await asyncio.to_thread(validate_upload, tmp_path, name)
                ocr_note = (
                    "\n\nThe text was read by OCR, so scan quality matters: check a few answers, "
                    "especially numbers and names."
                )
            final, previous = save_upload(tmp_path, config.docs_dir, name)
            try:
                total = faq_bot.reload()
            except Exception as exc:  # keep the old state: undo the file change
                rollback_upload(final, previous)
                try:
                    faq_bot.reload()
                except Exception:
                    pass
                await _safe_reply(update, f"Could not index {name}, so nothing changed: {exc}")
                return
            storage_warning = await _persist_call(context, "save_doc", name)
            _clear_memory(context)  # remembered answers may be stale now
            _invalidate_screens(context)
        except DocStoreError as exc:
            await _safe_reply(update, f"Not added: {exc}")
            return
        except OcrError as exc:
            await _safe_reply(update, f"Could not read the scanned PDF: {exc}")
            return
        except Exception as exc:
            log.exception("document upload failed: %s", exc)
            await _safe_reply(update, f"Could not download or save the file: {exc}")
            return
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    verb = "Replaced" if previous is not None else "Added"
    await _safe_reply(
        update,
        f"{verb} {name} ({sections} section{'s' if sections != 1 else ''}). "
        f"The bot now answers from {len(list_documents(config.docs_dir, _exclude(config)))} document(s), {total} chunks."
        f"{ocr_note}{storage_warning}",
    )


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/stats (admins): answered / unanswered counts, feedback votes and the most common unanswered questions this month."""
    config, _, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can see stats.")
        return
    await _safe_reply(update, _stats_text(config))


async def log_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/log (admins): recent questions and live-agent chats. /log export sends this month as a CSV file."""
    config, _, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can see the log.")
        return
    message = update.effective_message
    if message is not None and context.args and context.args[0].lower() == "export":
        try:
            data = await asyncio.to_thread(export_csv, config.questions_log, config.escalation_log)
            name = f"chat-log-{time.strftime('%Y-%m', time.gmtime())}.csv"
            await message.reply_document(document=data, filename=name)
        except Exception as exc:
            log.warning("log export failed: %s", exc)
            await _safe_reply(update, "Could not export the log right now.")
        return
    await _safe_reply(update, await asyncio.to_thread(_log_text, config))


def _log_text(config: Config) -> str:
    """The /log text: latest questions, plus the live-agent chats when handoff is on."""
    try:
        chats = recent_chats(config.escalation_log) if config.staff_chat_id else None
        return format_log(recent_questions(config.questions_log), chats)
    except Exception as exc:
        return f"Could not read the log: {exc}"


def _stats_text(config: Config) -> str:
    """The /stats text: question counts, plus the live-agent line when handoff is on."""
    try:
        text = format_stats(get_stats(config.questions_log, config.unanswered_log, config.feedback_log))
    except Exception as exc:
        return f"Could not read stats: {exc}"
    if config.staff_chat_id:
        try:
            text += "\n" + format_escalation_stats(get_escalation_stats(config.escalation_log))
        except Exception as exc:
            log.warning("could not read escalation stats: %s", exc)
    return text


GROUP_MODE_TEXT = {
    "mention": "only @mentions and replies to me",
    "questions": "@mentions, replies, and any message with a question mark",
    "all": "every message",
}


GROUP_MODE_USAGE = (
    "\n\nChange it: /groupmode mention | questions | all (or reset).\n"
    "questions and all need group privacy off in @BotFather (/setprivacy, Disable), "
    "or Telegram hides unaddressed messages from me."
)


def _group_mode_prompt(config: Config) -> str:
    """Text above the group-mode buttons in the Admin menu."""
    return (
        f"Group mode: {config.group_mode} ({GROUP_MODE_TEXT[config.group_mode]}).\n\n"
        "Pick one. Questions and Every message need group privacy off in @BotFather (/setprivacy, Disable)."
    )


async def _apply_group_mode(context: ContextTypes.DEFAULT_TYPE, arg: str) -> str:
    """Set the group mode (mention | questions | all | reset) and return the reply text.

    Shared by /groupmode and the Admin menu buttons. Saved when durable
    storage is on; reset goes back to GROUP_MODE from the environment.
    """
    config, _, _, _ = _bot_data(context)
    default = context.application.bot_data.get("default_group_mode", DEFAULT_GROUP_MODE)
    if arg == "reset":
        new_mode, stored = default, None
    elif arg in GROUP_MODES:
        new_mode, stored = arg, arg
    else:
        return f"Unknown mode {arg!r}.{GROUP_MODE_USAGE}"
    config.group_mode = new_mode  # live immediately
    persistence = context.application.bot_data.get("persistence")
    note = ""
    if persistence is None:
        note = "\n\n⚠️ Durable storage is off, so this lasts until the next restart."
    else:
        try:
            await asyncio.to_thread(persistence.save_settings, {"group_mode": stored})
        except Exception as exc:
            log.warning("could not store the group mode: %s", exc)
            note = f"\n\n⚠️ It is live, but I could not save it to durable storage ({exc}); it may be lost on the next redeploy."
    return f"Group mode is now {new_mode} ({GROUP_MODE_TEXT[new_mode]}).{note}"


async def groupmode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/groupmode shows the group answer mode; /groupmode mention|questions|all
    changes it (saved when durable storage is on); /groupmode reset goes back
    to GROUP_MODE from the environment (or the default)."""
    config, _, _, _ = _bot_data(context)
    user_id = update.effective_user.id if update.effective_user else None
    if not is_admin(config.admin_ids, user_id):
        await _safe_reply(update, "Only admins can change the group mode.")
        return
    arg = (context.args[0] if context.args else "").strip().lower()
    if not arg:
        await _safe_reply(update, f"Group mode: {config.group_mode} ({GROUP_MODE_TEXT[config.group_mode]}).{GROUP_MODE_USAGE}")
        return
    await _safe_reply(update, await _apply_group_mode(context, arg))


async def _answer_and_send(
    message,
    config: Config,
    faq_bot: FAQBot,
    question: str,
    user_id=None,
    chat_id=None,
    memory=None,
    quiet: bool = False,
    handoff: HandoffStore | None = None,
) -> None:
    """Shared by typed questions and button taps: answer, send (with 👍/👎
    buttons on real answers), log. Never raises. A follow-up question is
    answered in the context of the user's previous exchange (see
    src/memory.py); a delivered answer becomes that previous exchange.
    Memory is keyed by (chat, user), plus the topic inside a topic-enabled
    chat: a follow-up in a group reuses only the context from that group,
    not the user's DM, and a follow-up in one topic never uses another
    topic's context.

    quiet: the message was not addressed to the bot (GROUP_MODE questions/all),
    so when the documents have no answer the bot stays silent instead of
    replying with the fallback to ordinary chat. The question is still logged."""
    result = None
    delivered = False
    delivered_count = 0
    # Real Telegram always has both ids; the (chat, user) key keeps group
    # and DM context separate. Fall back to the user id alone when the
    # chat id is unknown (tests).
    # Inside a topic the key also carries the topic id, so topics do not
    # share follow-up context; outside topics it stays (chat, user).
    memory_key = conversation_key(chat_id, user_id, topic_thread_id(message))
    try:
        previous = memory.recall(memory_key) if memory is not None else None
        # Live signal while the LLM works: "typing..." refreshed every 4 s,
        # plus a short note when the question has to wait for a free slot.
        typing = start_typing(message)
        note = await send_queued_note(message, faq_bot.llm_busy(question, previous))
        try:
            result = await faq_bot.answer_async(question, previous=previous)
        finally:
            await stop_typing(typing)
            await remove_note(note)
        if quiet and result.mode == "fallback":
            delivered = True  # nothing to send; logged as unanswered below
            return
        if result.mode != "fallback":
            markup = _markup(feedback_buttons())
        elif handoff is not None and config.staff_chat_id and message.chat.type == "private":
            markup = _markup([[(HANDOFF_BUTTON, "ho:ask")]])  # the documents had no answer: offer a person
        else:
            markup = None
        await send_reply(message, result.text, markup)
        delivered = True
        if handoff is not None and message.chat.type == "private":
            handoff.record(message.chat.id, "user", question)
            handoff.record(message.chat.id, "bot", result.text)
        # A fallback reply is not an answer: remembering it would make the
        # next question look like a follow-up to something never answered.
        if memory is not None and result.mode != "fallback":
            memory.remember(memory_key, question, result.text)
    except Exception as exc:
        log.exception("failed to answer question: %s", exc)
        delivered_count = getattr(exc, "delivered", 0) or 0
        # Only send the fallback when the user got nothing at all. If some
        # chunks already went out, a fallback on top would contradict them.
        if delivered_count == 0:
            try:
                await message.reply_text(config.unknown_reply)
            except Exception:
                pass  # user may have blocked the bot; nothing more to do.
    finally:
        if result is not None:
            log_question(
                questions_log=config.questions_log,
                unanswered_log=config.unanswered_log,
                question=question,
                mode=result.mode,
                delivered=delivered,
                best_source=result.source,
            )
        else:
            log_question(
                questions_log=config.questions_log,
                unanswered_log=config.unanswered_log,
                question=question,
                mode="failed",
                delivered=False,
                best_source=None,
            )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Entry point for every text message.

    Order of checks: decide whether the message is meant for the bot (a DM, an
    @mention, a reply to the bot, or an "open" group message allowed by
    GROUP_MODE); apply the per-user cooldown and daily cap (silently for open
    group messages, because the user never asked the bot anything); strip the
    @mention and reject over-long questions; then answer. `quiet` is passed on
    for open group messages so the bot stays silent when it has no answer.
    """
    config, faq_bot, rate_limiter, daily_cap = _bot_data(context)
    message = update.effective_message
    if message is None or not message.text:
        return
    handoff = context.application.bot_data.get("handoff")
    if handoff is not None and config.staff_chat_id and message.chat.type == "private":
        session = handoff.get(message.chat.id)
        if session is not None:  # a person is on this chat: the bot stays out of it
            await _relay_to_staff(context, session, message)
            return
    bot_username = context.bot.username if context.bot else None
    is_reply = bool(
        message.reply_to_message
        and message.reply_to_message.from_user
        and context.bot
        and message.reply_to_message.from_user.id == context.bot.id
    )
    direct = is_addressed_to_bot(
        chat_type=message.chat.type,
        text=message.text,
        bot_username=bot_username,
        is_reply_to_bot=is_reply,
    )
    open_message = not direct and is_open_group_message(
        chat_type=message.chat.type, text=message.text, group_mode=config.group_mode
    )
    if not direct and not open_message:
        return
    user_id = update.effective_user.id if update.effective_user else None
    # Open (unaddressed) group messages never get wait/limit notices: the
    # user did not ask the bot anything, so the bot just stays quiet.
    if user_id is not None and rate_limiter.is_limited(user_id):
        if not open_message:
            await _safe_reply(update, "One moment — please wait a few seconds between questions.")
        return
    if user_id is not None and daily_cap.check(user_id):
        if not open_message:
            await _safe_reply(
                update,
                f"You have reached today's limit of {daily_cap.limit} questions — please try again tomorrow.",
            )
        return
    # The @mention that addressed the bot in a group is not part of the
    # question: strip it before retrieval and logging.
    question = strip_mention(message.text, bot_username)
    if not question:
        return
    if len(question) > MAX_QUESTION_CHARS:
        await _safe_reply(update, "Please keep your question under 2000 characters.")
        return
    order_id = find_order_number(question) if context.application.bot_data.get("orders") is not None else None
    if order_id is not None and not open_message:
        await _answer_order(context, message, config, question, order_id, user_id, handoff)
        return
    await _answer_and_send(
        message,
        config,
        faq_bot,
        question,
        user_id=user_id,
        chat_id=message.chat.id,
        memory=context.application.bot_data.get("memory"),
        quiet=open_message,
        handoff=handoff,
    )


def _invalidate_screens(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Drop the cached menu screens (used after the documents change)."""
    screens = context.application.bot_data.get("screens")
    if screens is not None:
        screens.clear()


def _screen(
    context: ContextTypes.DEFAULT_TYPE, faq_bot: FAQBot, name: str, page: int = 0, admin: bool = False, owner: bool = False
):
    """One menu screen as (text, rows), built once per documents version and then
    served from the cache. name: home | help | questions | admin."""
    screens = context.application.bot_data.get("screens")
    if screens is None:
        screens = context.application.bot_data["screens"] = ScreenCache()
    page = clamp_page(page, MAX_QUESTIONS) if name == "questions" else 0

    def build():
        if name == "questions":
            questions = faq_bot.question_list(MAX_QUESTIONS)
            if not questions:
                return NO_QUESTIONS_TEXT, back_rows()
            return "Tap a question:", question_page(questions, page)
        if name == "admin":
            return ADMIN_TEXT, admin_menu(owner=owner)
        menu = main_menu(admin=admin, owner=owner, has_questions=bool(faq_bot.question_list(1)))
        if name == "help":
            return HELP_TEXT, menu
        return START_TEXT + faq_bot.sample_questions(), menu

    version = (faq_bot.docs_fingerprint, len(faq_bot.chunks))
    return screens.get((name, page, admin, owner), version, build)


async def _edit_menu(query, text: str, rows=None) -> bool:
    """Edit the menu message in place. True when it now shows `text` (including
    Telegram's "message is not modified"); False on any other failure. Never raises."""
    try:
        await query.edit_message_text(text, reply_markup=_markup(rows) if rows else None)
        return True
    except Exception as exc:
        if "not modified" in str(exc).lower():
            return True
        log.warning("menu edit failed: %s", exc)
        return False


async def _show_screen(update: Update, query, text: str, rows) -> None:
    """Show a screen by editing the tapped message; a new message only if the edit fails."""
    if not await _edit_menu(query, text, rows):
        await _safe_reply(update, text, _markup(rows))


async def _answer_in_menu(query, context: ContextTypes.DEFAULT_TYPE, question: str, page: int, user_id) -> None:
    """A tapped question: edit the menu message into the answer, with vote and
    Back buttons. Same rules as a typed question (follow-up memory, fallback
    replies are not remembered, logging). Never raises."""
    config, faq_bot, _, _ = _bot_data(context)
    message = query.message
    if message is None:
        return
    memory = context.application.bot_data.get("memory")
    memory_key = conversation_key(message.chat.id, user_id, topic_thread_id(message))
    back = back_rows(f"menu:qp:{page}", "⬅️ Back to questions")
    result = None
    delivered = False
    try:
        previous = memory.recall(memory_key) if memory is not None else None
        if not faq_bot.is_cached(question, previous):
            note = "⏳ Busy right now, one moment…" if faq_bot.llm_busy(question, previous) else "🔎 Looking it up…"
            await _edit_menu(query, note)  # buttons off while working, so no double taps
        result = await faq_bot.answer_async(question, previous=previous)
        fallback = result.mode == "fallback"
        votes = None if fallback else _markup(feedback_buttons())
        if len(result.text) > 4096:
            await _edit_menu(query, LONG_ANSWER_TEXT, back)
            await send_reply(message, result.text, votes)
            delivered = True
        else:
            delivered = await _edit_menu(query, result.text, answer_buttons(page, feedback=not fallback))
            if not delivered:
                await send_reply(message, result.text, votes)
                delivered = True
        if memory is not None and not fallback:
            memory.remember(memory_key, question, result.text)
    except Exception as exc:
        log.exception("failed to answer menu question: %s", exc)
        if (getattr(exc, "delivered", 0) or 0) == 0:
            await _edit_menu(query, config.unknown_reply, back)
    finally:
        log_question(
            questions_log=config.questions_log,
            unanswered_log=config.unanswered_log,
            question=question,
            mode=result.mode if result is not None else "failed",
            delivered=delivered,
            best_source=result.source if result is not None else None,
        )


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Inline-button taps. Menu screens and answers are edited in place in the
    message that was tapped; limits show as popups, so the menu stays put."""
    query = update.callback_query
    if query is None:
        return
    config, faq_bot, rate_limiter, daily_cap = _bot_data(context)
    parsed = parse_callback(query.data)
    user_id = update.effective_user.id if update.effective_user else None

    async def ack(text: str | None = None, alert: bool = False) -> None:
        """Answer the callback query; Telegram keeps the button spinning until this happens."""
        # Always answer the query, or the button keeps spinning in Telegram.
        try:
            if alert:
                await query.answer(text, show_alert=True)
            else:
                await query.answer(text)
        except Exception as exc:
            log.warning("answerCallbackQuery failed: %s", exc)

    if query.data == HANDOFF_CALLBACK:
        await ack()
        message = query.message
        if message is not None and getattr(message.chat, "type", "") == "private":
            text = await _start_handoff(context, message.chat.id, update.effective_user, "unanswered")
            await _safe_reply(update, text)
        return
    if parsed is None:
        await ack()
        return
    admin = is_admin(config.admin_ids, user_id)
    owner = is_owner(config, user_id)

    if parsed["type"] == "question":
        questions = faq_bot.question_list(MAX_QUESTIONS)
        if parsed["index"] >= len(questions):
            await ack(STALE_LIST_TEXT, alert=True)
            return
        # Limits are popups, answered instead of the plain ack, so the menu stays as it is.
        if user_id is not None and rate_limiter.is_limited(user_id):
            await ack(TOO_FAST_TEXT, alert=True)
            return
        if user_id is not None and daily_cap.check(user_id):
            await ack(
                f"You have reached today's limit of {daily_cap.limit} questions — please try again tomorrow.",
                alert=True,
            )
            return
        await ack()
        await _answer_in_menu(query, context, questions[parsed["index"]], page_of(parsed["index"]), user_id)
        return

    if parsed["type"] == "feedback":
        try:
            log_feedback(
                feedback_log=config.feedback_log,
                vote=parsed["vote"],
                preview=getattr(query.message, "text", None),
            )
        except Exception as exc:
            log.warning("failed to log feedback: %s", exc)
        await ack("Thanks for the feedback! 👍" if parsed["vote"] == "up" else "Thanks — we will improve the documents. 👎")
        try:  # remove only the vote row, so one answer can't be voted on twice but Back/Home stay
            keyboard = getattr(getattr(query.message, "reply_markup", None), "inline_keyboard", None) or []
            rows = []
            for row in keyboard:
                kept = [b for b in row if not str(getattr(b, "callback_data", "")).startswith("fb:")]
                if kept:
                    rows.append(kept)
            await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(rows) if rows else None)
        except Exception as exc:
            log.warning("could not remove feedback buttons: %s", exc)
        return

    if parsed["type"] == "menu":
        action = parsed["action"]
        if action == "noop":
            await ack()
            return
        if action == "admin" and not admin:
            await ack("Admins only.", alert=True)
            return
        await ack()
        if action == "page":
            text, rows = _screen(context, faq_bot, "questions", page=parsed["page"])
        elif action in ("questions", "help", "admin"):
            text, rows = _screen(context, faq_bot, action, admin=admin, owner=owner)
        else:  # home
            text, rows = _screen(context, faq_bot, "home", admin=admin, owner=owner)
        await _show_screen(update, query, text, rows)
        return

    if parsed["type"] == "access":
        access = context.application.bot_data.get("access")
        if access is None or not owner:
            await ack("Owner only.")
            return
        message = query.message
        if getattr(getattr(message, "chat", None), "type", "private") != "private":
            await ack("Open Access in a private chat with me.", alert=True)
            return
        await ack()
        try:
            text, rows = await asyncio.to_thread(access_screen, access, parsed, user_id)
        except Exception as exc:
            log.warning("access screen failed: %s", exc)
            return
        await _show_screen(update, query, text, rows)
        return

    if parsed["type"] == "delete":
        await _on_delete(update, query, context, parsed, owner, user_id, ack)
        return

    if parsed["type"] == "admin":
        if not admin:
            await ack("Admins only.", alert=True)
            return
        await ack()
        action = parsed["action"]
        if action == "reload":
            try:
                async with _docs_lock(context):
                    count = await asyncio.to_thread(faq_bot.reload)
            except Exception as exc:  # keep the old index on a bad reload
                text = f"Could not reload documents: {exc}"
            else:
                _clear_memory(context)
                _invalidate_screens(context)
                text = f"Documents reloaded: {count} chunks indexed."
        elif action == "stats":
            text = _stats_text(config)
        elif action == "docs":
            text = _docs_text(config)
        elif action == "log":
            text = _log_text(config)
        elif action == "groupmode":
            text = _group_mode_prompt(config)
            await _show_screen(update, query, text, group_mode_buttons(config.group_mode))
            return
        elif action == "gm":
            text = await _apply_group_mode(context, parsed["mode"])
            await _show_screen(update, query, text, group_mode_buttons(config.group_mode))
            return
        else:  # upload
            text = UPLOAD_TEXT
        await _show_screen(update, query, text, back_rows("menu:admin"))
        return
    await ack()


async def _wipe_docs(context: ContextTypes.DEFAULT_TYPE) -> str:
    """Put the documents back to the deployed ones and clear the stored copies.

    Runs under the documents lock. If the index cannot be rebuilt the previous
    documents are put back, so nothing changes."""
    config, faq_bot, _, _ = _bot_data(context)
    persistence = context.application.bot_data.get("persistence")
    defaults = context.application.bot_data.get("default_docs")
    async with _docs_lock(context):
        undo = await asyncio.to_thread(reset_documents, config.docs_dir, defaults, _exclude(config))
        try:
            count = await asyncio.to_thread(faq_bot.reload)
        except Exception as exc:  # the old documents go back; the old index is still serving
            try:
                await asyncio.to_thread(undo)
                await asyncio.to_thread(faq_bot.reload)
            except Exception:
                log.exception("could not put the documents back after a failed reset")
                raise WipeError(
                    f"the index could not be rebuilt ({exc}) and the previous documents could not be put back; check /docs and run /reload"
                ) from exc
            raise WipeError(f"nothing changed ({exc})") from exc
        _clear_memory(context)
        _invalidate_screens(context)
        base = f"back to the deployed documents ({count} chunks indexed)"
        if persistence is None:
            return base
        try:
            failed = await asyncio.to_thread(persistence.wipe_docs)
        except Exception as exc:
            return f"{base}, but the stored document list was NOT cleared ({exc}); your uploads may return after a redeploy"
        if failed:
            return f"{base}, but these stored copies remain: {', '.join(failed[:5])}"
        return base


async def _wipe_logs(context: ContextTypes.DEFAULT_TYPE) -> str:
    """Delete the monthly log files on disk and their stored copies."""
    config, _, _, _ = _bot_data(context)
    persistence = context.application.bot_data.get("persistence")
    bases = [b for b in (config.questions_log, config.unanswered_log, config.feedback_log, config.escalation_log) if b]
    removed = await asyncio.to_thread(delete_log_files, bases)
    if persistence is None:
        return f"deleted ({removed} on disk)"
    try:
        stored, failed = await asyncio.to_thread(persistence.wipe_logs, bases)
    except Exception as exc:
        raise WipeError(f"the {removed} file(s) on disk are deleted, but the stored copies could not be removed ({exc})") from exc
    if failed:
        raise WipeError(f"deleted {removed} on disk and {stored} stored, but these stored copies remain: {', '.join(failed[:5])}")
    return f"deleted ({removed} on disk, {stored} in storage)"


async def _wipe_settings(context: ContextTypes.DEFAULT_TYPE) -> str:
    """Group mode back to GROUP_MODE from the environment, and drop the stored value."""
    config, _, _, _ = _bot_data(context)
    config.group_mode = context.application.bot_data.get("default_group_mode", DEFAULT_GROUP_MODE)
    persistence = context.application.bot_data.get("persistence")
    if persistence is None:
        return "reset to default (storage is off)"
    try:
        await asyncio.to_thread(persistence.save_settings, {"group_mode": None})
    except Exception as exc:
        raise WipeError(f"reset now, but the stored setting was not cleared ({exc}); it may return after a redeploy") from exc
    return "reset to default"


async def _wipe_access(context: ContextTypes.DEFAULT_TYPE) -> str:
    """Clear the saved passphrase, granted people and invite codes."""
    access = context.application.bot_data.get("access")
    if access is None:
        raise WipeError("access control is not available")
    await asyncio.to_thread(access.wipe)
    text = "granted people, invite codes and the saved passphrase cleared"
    if access.passphrase_source() == "env":
        text += " (ADMIN_PASSPHRASE from the environment still applies)"
    return text


_WIPERS = {"docs": _wipe_docs, "logs": _wipe_logs, "settings": _wipe_settings, "access": _wipe_access}


async def _on_delete(update: Update, query, context: ContextTypes.DEFAULT_TYPE, parsed: dict, owner: bool, user_id, ack) -> None:
    """Delete data screens (owner only, private chat): pick a category, confirm, run.

    A confirmation is valid for CONFIRM_SECONDS, for the person who asked, for
    one category, and once."""
    if not owner:
        await ack("Owner only.", alert=True)
        return
    if getattr(getattr(query.message, "chat", None), "type", "private") != "private":
        await ack("Open Delete data in a private chat with me.", alert=True)
        return
    pending = context.application.bot_data.setdefault("delete_pending", {})
    action = parsed["action"]
    if action == "home":
        await ack()
        pending.pop(user_id, None)
        await _show_screen(update, query, DELETE_TEXT, delete_menu())
        return
    cat = parsed["cat"]
    if action == "cat":
        await ack()
        pending[user_id] = (cat, time.monotonic() + CONFIRM_SECONDS)
        await _show_screen(update, query, CONFIRM_TEXT[cat], delete_confirm(cat))
        return
    entry = pending.pop(user_id, None)  # one confirmation = one deletion
    if entry is None or entry[0] != cat or time.monotonic() > entry[1]:
        await ack("Confirmation expired. Please start over.", alert=True)
        return
    await ack()
    results = []
    for target in (["docs", "logs", "settings", "access"] if cat == "all" else [cat]):
        label = DELETE_CATEGORIES[target]
        try:
            results.append(f"{label}: {await _WIPERS[target](context)}")
        except Exception as exc:
            log.warning("delete %s failed: %s", target, exc)
            results.append(f"{label}: failed ({exc})")
    await _show_screen(update, query, "Deletion results:\n\n" + "\n".join(results), back_rows("menu:admin"))


ORDER_PRIVATE_TEXT = "For your privacy, send me your order number in a private chat."
ORDER_TOO_FAST_TEXT = "One moment — please wait a few seconds between order checks."
ORDER_NOT_FOUND_TEXT = "I could not find order {order}. Please check the number and try again."
ORDER_DOWN_TEXT = "I cannot check orders right now. Please try again in a few minutes."


async def _answer_order(context, message, config: Config, question: str, order_id: str, user_id, handoff) -> None:
    """Order status for a typed order number: private chats only, limited per person,
    answered from the order source within ORDER_TIMEOUT. Never raises. The question is logged
    with the number hidden."""
    adapter = context.application.bot_data["orders"]
    if message.chat.type != "private":
        await _safe_reply_message(message, ORDER_PRIVATE_TEXT)
        return
    limiter = context.application.bot_data["order_limiter"]
    cap = context.application.bot_data["order_cap"]
    if user_id is not None and limiter.is_limited(user_id):
        await _safe_reply_message(message, ORDER_TOO_FAST_TEXT)
        return
    if user_id is not None and cap.check(user_id):
        await _safe_reply_message(message, f"You have reached today's limit of {cap.limit} order checks — please try again tomorrow.")
        return
    markup = None
    mode = "order"
    try:
        info = await asyncio.to_thread(adapter.lookup, order_id)
    except OrderLookupError as exc:
        log.warning("order lookup failed: %s", exc)
        text, mode = ORDER_DOWN_TEXT, "failed"
    except Exception as exc:  # a broken adapter must not take the bot down
        log.exception("order lookup crashed: %s", exc)
        text, mode = ORDER_DOWN_TEXT, "failed"
    else:
        if info is None:
            text, mode = ORDER_NOT_FOUND_TEXT.format(order=order_id), "fallback"
        else:
            text = format_order(info)
    if mode != "order" and config.staff_chat_id and handoff is not None:
        markup = _markup([[(HANDOFF_BUTTON, HANDOFF_CALLBACK)]])
    delivered = False
    try:
        await send_reply(message, text, markup)
        delivered = True
        if handoff is not None:
            handoff.record(message.chat.id, "user", mask_order_number(question, order_id))
            handoff.record(message.chat.id, "bot", text)
    except Exception as exc:
        log.warning("order reply failed: %s", exc)
    finally:
        log_question(
            questions_log=config.questions_log,
            unanswered_log=config.unanswered_log,
            question=mask_order_number(question, order_id),
            mode=mode,
            delivered=delivered,
            best_source="orders",
        )


async def _safe_reply_message(message, text: str) -> None:
    """Reply to a message and never raise (a blocked user must not cause an error)."""
    try:
        await message.reply_text(text)
    except Exception as exc:
        log.warning("reply failed: %s", exc)


HANDOFF_CALLBACK = "ho:ask"
HANDOFF_BUTTON = "🙋 Talk to a person"
HANDOFF_OFF_TEXT = "Live agents are not set up for this bot."
HANDOFF_OPENED_TEXT = "🙋 I have passed this to our team. They will reply here. Send /endchat to go back to the bot."
HANDOFF_ALREADY_TEXT = "You are already connected to our team. Just type your message. /endchat goes back to the bot."
HANDOFF_DOWN_TEXT = "I could not reach our team right now. Please try again in a moment."
HANDOFF_ENDED_TEXT = "The chat with our team has ended. Ask me anything else."
HANDOFF_NONE_TEXT = "You are not chatting with our team."
HANDOFF_PRIVATE_TEXT = "Send /human in a private chat with me."


def _handoff_ready(context: ContextTypes.DEFAULT_TYPE):
    """(config, store) when live-agent handoff is on, else None."""
    config = context.application.bot_data["config"]
    store = context.application.bot_data.get("handoff")
    if store is None or not config.staff_chat_id:
        return None
    return config, store


async def _start_handoff(context: ContextTypes.DEFAULT_TYPE, chat_id: int, user, reason: str) -> str:
    """Open a live-agent chat: post the recent conversation in the staff chat
    (in a new topic when it has topics) and log it. Returns the text for the customer."""
    ready = _handoff_ready(context)
    if ready is None:
        return HANDOFF_OFF_TEXT
    config, store = ready
    name = (name_of(user.first_name, user.last_name, user.username) if user else "") or "Customer"
    session, created = store.open(chat_id, user.id if user else None, name, reason)
    if not created:
        return HANDOFF_ALREADY_TEXT
    turns = store.transcript(chat_id)
    try:
        thread_id = None
        chat = await context.bot.get_chat(config.staff_chat_id)
        if getattr(chat, "is_forum", False):
            topic = await context.bot.create_forum_topic(config.staff_chat_id, name[:100])
            thread_id = topic.message_thread_id
        sent = await context.bot.send_message(
            config.staff_chat_id, staff_header(session, turns), message_thread_id=thread_id
        )
    except Exception as exc:
        log.warning("handoff: could not post to the staff chat: %s", exc)
        store.close(chat_id)
        return HANDOFF_DOWN_TEXT
    store.attach(chat_id, thread_id, sent.message_id)
    log_escalation(config.escalation_log, "opened", session, turns)
    return HANDOFF_OPENED_TEXT


async def _relay_to_staff(context: ContextTypes.DEFAULT_TYPE, session, message) -> None:
    """A customer message during a live chat goes to the staff chat."""
    ready = _handoff_ready(context)
    if ready is None:
        return
    config, store = ready
    store.record(session.chat_id, "user", message.text)
    try:
        sent = await context.bot.send_message(
            config.staff_chat_id,
            f"{session.name}: {message.text}"[:4096],
            message_thread_id=session.thread_id,
            reply_to_message_id=None if session.thread_id else session.header_id,
        )
    except Exception as exc:
        log.warning("handoff: could not relay a message to the staff chat: %s", exc)
        try:
            await message.reply_text(HANDOFF_DOWN_TEXT)
        except Exception:
            pass
        return
    store.track(session.chat_id, sent.message_id)


def _close_session(context: ContextTypes.DEFAULT_TYPE, chat_id: int, by: str):
    """Close a live chat and write the closing record. Returns the session, or None."""
    ready = _handoff_ready(context)
    if ready is None:
        return None
    config, store = ready
    session = store.get(chat_id)
    if session is None:
        return None
    turns = store.transcript(chat_id)
    store.close(chat_id)
    log_escalation(config.escalation_log, "closed", session, turns, closed_by=by)
    return session


async def human_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/human (private chat): hand the chat over to a person."""
    chat = update.effective_chat
    if chat is None or chat.type != "private":
        await _safe_reply(update, HANDOFF_PRIVATE_TEXT)
        return
    await _safe_reply(update, await _start_handoff(context, chat.id, update.effective_user, "requested"))


async def endchat_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/endchat (customer): leave the live chat and go back to the bot."""
    chat = update.effective_chat
    if chat is None or _handoff_ready(context) is None:
        await _safe_reply(update, HANDOFF_NONE_TEXT)
        return
    session = _close_session(context, chat.id, "customer")
    if session is None:
        await _safe_reply(update, HANDOFF_NONE_TEXT)
        return
    await _safe_reply(update, HANDOFF_ENDED_TEXT)
    config = context.application.bot_data["config"]
    try:
        await context.bot.send_message(
            config.staff_chat_id,
            f"{session.name} ended the chat.",
            message_thread_id=session.thread_id,
            reply_to_message_id=None if session.thread_id else session.header_id,
        )
    except Exception as exc:
        log.warning("handoff: could not tell the staff chat the customer left: %s", exc)


def _staff_session(context: ContextTypes.DEFAULT_TYPE, message):
    """The live chat a staff-chat message belongs to: its topic, else the message it replies to."""
    ready = _handoff_ready(context)
    if ready is None:
        return None
    _, store = ready
    thread_id = message.message_thread_id if getattr(message, "is_topic_message", False) else None
    reply = getattr(message, "reply_to_message", None)
    return store.find(thread_id=thread_id, reply_to=reply.message_id if reply is not None else None)


async def on_staff_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """An agent's message in the staff chat goes to the customer of that topic (or of the message replied to)."""
    message = update.effective_message
    if message is None or not message.text:
        return
    if message.from_user is not None and message.from_user.is_bot:
        return
    session = _staff_session(context, message)
    if session is None:
        return
    _, store = _handoff_ready(context)
    try:
        await context.bot.send_message(session.chat_id, message.text)
    except Exception as exc:
        log.warning("handoff: could not deliver an agent message: %s", exc)
        await _safe_reply(update, "Could not deliver that message (the customer may have blocked the bot).")
        return
    store.record(session.chat_id, "agent", message.text)


async def done_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/done (staff chat): end the live chat of this topic (or of the message replied to); the customer goes back to the bot."""
    message = update.effective_message
    if message is None:
        return
    session = _staff_session(context, message)
    if session is None:
        await _safe_reply(update, "Use /done inside a customer's topic, or reply to one of their messages.")
        return
    _close_session(context, session.chat_id, "agent")
    try:
        await context.bot.send_message(session.chat_id, HANDOFF_ENDED_TEXT)
    except Exception as exc:
        log.warning("handoff: could not tell the customer the chat ended: %s", exc)
    await _safe_reply(update, f"Chat with {session.name} closed. They are back with the bot.")


async def on_non_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Photos, stickers, voice notes and so on: reply with a hint instead of staying silent."""
    # Photos, stickers, voice etc. get a hint instead of silence.
    await _safe_reply(update, "Please send your question as text — I answer from the documents.")


def _chunk_title(chunk) -> str:
    """The chunk's own ## heading, or its first line, for inline results."""
    for line in chunk.text.splitlines():
        if line.startswith("## "):
            # Telegram caps article titles at 256 chars; a very long
            # heading would make the whole answer call fail.
            return line[3:].strip()[:256]
    lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
    return (lines[0][:60] if lines else "Document")


def _chunk_article(index: int, chunk, title: str | None = None) -> InlineQueryResultArticle:
    """One inline-query result: the chunk's text, verbatim, as a selectable article.

    The title is the chunk's own heading and the description is a one-line
    preview; the message text is cut at Telegram's 4096-character limit.
    """
    # Telegram's message_text limit for inline results; mark a truncation
    # so a cut-off sentence does not read as a complete answer.
    text = chunk.text if len(chunk.text) <= 4096 else chunk.text[:4095] + "…"
    return InlineQueryResultArticle(
        id=str(index),
        title=title or _chunk_title(chunk),
        description=" ".join(chunk.text.split())[:120],
        input_message_content=InputTextMessageContent(text),
    )


INLINE_THROTTLE_SECONDS = 2.0  # per user; Telegram sends a query per keystroke


async def on_inline_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Inline mode: @botname <question> in any chat searches the documents
    — no need to add the bot. Results are the matching chunks verbatim: no
    LLM call, not logged, and the daily cap does not apply. An empty query
    shows the documents' own section headings to browse. The keyword
    relevance floor applies here too (vector mode returns nearest chunks
    with no threshold, so a nonsense query would otherwise present
    off-topic chunks as answers), and inline queries are throttled per
    user because Telegram sends one per keystroke and a vector lookup is
    a paid embedding call."""
    query = update.inline_query
    if query is None:
        return
    config, faq_bot, _, _ = _bot_data(context)
    try:
        # Throttle before any retrieval: a keystroke storm must not turn
        # into a storm of paid embedding calls.
        from_user = getattr(query, "from_user", None)
        inline_user = from_user.id if from_user is not None else None
        throttle = context.application.bot_data.get("inline_throttle")
        if inline_user is not None and throttle is not None:
            now = time.time()
            last = throttle.get(inline_user)
            if last is not None and now - last < INLINE_THROTTLE_SECONDS:
                await query.answer([], cache_time=60)
                return
            throttle[inline_user] = now
        text = (query.query or "").strip()
        if text:
            hits = faq_bot.retrieve(text)
            # Keyword floor on top of whatever retrieve returned: in
            # vector mode retrieve trusts the vector ranking (no
            # threshold), so filter here — a chunk must share a content
            # word with the query to be shown as an answer.
            hits = search_chunks(
                [hit.chunk for hit in hits], text,
                min_score=config.min_score, top_k=5,
            )
            articles = [_chunk_article(i, hit.chunk) for i, hit in enumerate(hits[:5])]
        else:
            # No retrieval at all: find each heading's own chunk directly.
            # (retrieve(heading) in vector mode can return a chunk that
            # does not contain that heading, so title and body would
            # disagree — and it would cost an embedding call per heading.)
            articles = []
            for i, heading in enumerate(faq_bot.question_list(5)):
                chunk = next(
                    (c for c in faq_bot.chunks
                     if c.text.splitlines() and c.text.splitlines()[0] == f"## {heading}"),
                    None,
                )
                if chunk is not None:
                    articles.append(_chunk_article(i, chunk, title=heading))
        await query.answer(articles, cache_time=60)
    except Exception as exc:
        log.warning("inline query failed: %s", exc)
        try:
            await query.answer([], cache_time=60)
        except Exception:
            pass  # nothing more to do — the user just sees no results


def _cut_guest(text: str) -> str:
    """A guest message is one Telegram message: cut a text over the 4096-character limit (with a "…")."""
    return text if len(text) <= 4096 else text[:4095] + "…"


async def _post_guest(bot, guest_query_id: str, text: str) -> tuple[bool, str | None]:
    """Post `text` as the bot's answer to one guest query (answerGuestQuery).
    Returns (accepted, inline_message_id): the id is what editMessageText needs
    to change this message later (None when Telegram did not return one).
    Never raises."""
    result = InlineQueryResultArticle(
        id="1",
        title="Answer",
        input_message_content=InputTextMessageContent(_cut_guest(text)),
    )
    try:
        sent = await bot.answer_guest_query(guest_query_id=guest_query_id, result=result)
    except Exception as exc:  # expired query, chat gone, flood control
        log.warning("guest answer failed: %s", exc)
        return False, None
    return True, getattr(sent, "inline_message_id", None)


async def _answer_guest(bot, guest_query_id: str, text: str) -> bool:
    """Post `text` as the one and only answer to a guest query. Never raises;
    returns True when Telegram accepted it."""
    accepted, _ = await _post_guest(bot, guest_query_id, text)
    return accepted


async def _edit_guest(bot, inline_message_id: str, text: str) -> bool:
    """Replace the text of a message posted with answerGuestQuery (the
    "thinking" placeholder) by the real answer. One retry after a short wait,
    since a failed edit would leave the placeholder as the final message.
    Never raises; returns True when Telegram accepted the edit."""
    text = _cut_guest(text)
    for attempt in (1, 2):
        try:
            await bot.edit_message_text(text, inline_message_id=inline_message_id)
            return True
        except Exception as exc:
            log.warning("guest edit failed (attempt %d): %s", attempt, exc)
            if attempt == 1:
                await asyncio.sleep(GUEST_EDIT_RETRY_DELAY)
    return False


async def on_guest_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Guest chat mode (Bot API 10.0): someone typed @botname <question> in a
    chat the bot is not a member of, and Telegram sent it here as a
    guest_message. The bot answers with answerGuestQuery, which posts one
    message into that chat.

    Same rules as any question: answers come only from the documents, the
    per-user cooldown and daily cap apply, and the question is logged. Unlike
    group mode the person asked the bot directly, so every query gets a reply
    (the "I don't know" fallback, a limit notice, or a hint). There is no
    typing indicator (the bot is not in the chat), no follow-up memory (the
    chat is unknown territory) and no 👍/👎 buttons.

    A real answer can take 15-40 s, so (unless GUEST_PLACEHOLDER=off) the bot
    first posts a short "thinking" message, then edits it into the answer with
    editMessageText via the inline_message_id that answerGuestQuery returns.
    Instant replies (limit notices, the hint) are still a single message.
    """
    message = update.guest_message
    if message is None or not message.guest_query_id:
        return
    config, faq_bot, rate_limiter, daily_cap = _bot_data(context)
    query_id = message.guest_query_id
    user = message.from_user or message.guest_bot_caller_user
    user_id = user.id if user else None
    bot = context.bot
    # Ids only, never the question text: enough to see in the logs that
    # Telegram delivered a guest query and what became of it.
    log.info("Guest query received (user %s, chat type %s).", user_id, getattr(message.chat, "type", None))
    if user_id is not None and rate_limiter.is_limited(user_id):
        await _answer_guest(bot, query_id, "One moment — please wait a few seconds between questions.")
        return
    if user_id is not None and daily_cap.check(user_id):
        await _answer_guest(
            bot,
            query_id,
            f"You have reached today's limit of {daily_cap.limit} questions — please try again tomorrow.",
        )
        return
    question = strip_mention(message.text or message.caption or "", bot.username if bot else None)
    if not question:
        await _answer_guest(bot, query_id, GUEST_HINT)
        return
    if len(question) > MAX_QUESTION_CHARS:
        await _answer_guest(bot, query_id, "Please keep your question under 2000 characters.")
        return
    result = None
    delivered = False
    started = time.monotonic()
    use_placeholder = os.environ.get("GUEST_PLACEHOLDER", "on").strip().lower() not in ("off", "0", "false", "no")
    inline_message_id = None
    try:
        if use_placeholder:
            accepted, inline_message_id = await _post_guest(bot, query_id, random.choice(GUEST_PLACEHOLDERS))
            if not accepted:
                return  # query expired or chat gone: do not spend an LLM call on it
            if not inline_message_id:
                # Without this id the placeholder cannot become the answer.
                log.warning("Telegram returned no inline_message_id for the guest message; set GUEST_PLACEHOLDER=off.")
                return
        try:
            result = await faq_bot.answer_async(question)
            text = result.text
        except Exception as exc:
            log.exception("failed to answer guest question: %s", exc)
            text = config.unknown_reply
        if inline_message_id:
            delivered = await _edit_guest(bot, inline_message_id, text)
        else:
            delivered = await _answer_guest(bot, query_id, text)
        log.info(
            "Guest query answered (mode %s, delivered %s, %.1fs).",
            result.mode if result is not None else "failed",
            delivered,
            time.monotonic() - started,
        )
    finally:
        log_question(
            questions_log=config.questions_log,
            unanswered_log=config.unanswered_log,
            question=question,
            mode=result.mode if result is not None else "failed",
            delivered=delivered,
            best_source=result.source if result is not None else None,
        )


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Global error handler: log and swallow, so one failed reply never takes the whole bot down."""
    # Log and swallow: a failed reply must never take the whole bot down.
    log.exception("unhandled bot error: %s", context.error)


async def _post_init(app: Application) -> None:
    """Runs once after start-up: publish the command list and the bot's intro text (never fatal if it fails)."""
    # "/" command list + "What can this bot do?" intro (logged, never fatal).
    config = app.bot_data["config"]
    await setup_bot_menu(
        app.bot,
        config.admin_ids,
        description=config.bot_description,
        short_description=config.bot_short_description,
    )


def create_application(config: Config, faq_bot: FAQBot, access: Access | None = None) -> Application:
    """Build the Telegram application (handlers share config/bot via bot_data)."""
    # concurrent_updates: one slow answer must not block everyone else's.
    app = (
        Application.builder()
        .token(config.bot_token)
        .concurrent_updates(config.concurrent_updates)
        .post_init(_post_init)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["faq_bot"] = faq_bot
    if access is not None:
        app.bot_data["access"] = access
        # Passphrase gate: runs before every other handler (group -1).
        app.add_handler(TypeHandler(Update, access_gate), group=-1)
    app.bot_data["rate_limiter"] = RateLimiter(RATE_LIMIT_SECONDS)
    app.bot_data["daily_cap"] = DailyCap(DAILY_LIMIT)
    # Last exchange per user, so follow-up questions have context.
    app.bot_data["memory"] = ConversationMemory()
    # Last inline-query time per user, so a keystroke storm does not turn
    # into a storm of paid embedding calls.
    app.bot_data["inline_throttle"] = {}
    app.bot_data["docs_lock"] = asyncio.Lock()
    # Live-agent chats and short transcripts (in memory only).
    app.bot_data["handoff"] = HandoffStore()
    # Order status lookup (None when ORDER_SOURCE is empty) and its per-person limits.
    app.bot_data["orders"] = build_adapter(config.order_source, config.order_api_token, config.order_timeout)
    app.bot_data["order_limiter"] = RateLimiter(config.order_rate_seconds)
    app.bot_data["order_cap"] = DailyCap(config.order_daily_limit)
    # Rendered menu screens (home, help, question pages, admin), rebuilt when the documents change.
    app.bot_data["screens"] = ScreenCache()
    # Owner-only access management (others get no reply).
    app.add_handler(CommandHandler("passphrase", passphrase_command))
    app.add_handler(CommandHandler("grants", grants_command))
    app.add_handler(CommandHandler("revoke", revoke_command))
    app.add_handler(CommandHandler("invite", invite_command))
    app.add_handler(CommandHandler("invites", invites_command))
    app.add_handler(CommandHandler("revokeinvite", revokeinvite_command))
    # Guest queries first: the generic text handler below would also match a
    # guest_message, and the bot cannot reply_text into a chat it is not in.
    app.add_handler(MessageHandler(filters.UpdateType.GUEST_MESSAGE, on_guest_message))
    app.add_handler(CommandHandler(["start", "menu"], start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("reload", reload))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("log", log_command))
    app.add_handler(CommandHandler("groupmode", groupmode_command))
    app.add_handler(CommandHandler("docs", docs_command))
    app.add_handler(CommandHandler("deldoc", deldoc_command))
    # Live-agent handoff: customers use /human and /endchat in private; agents answer in the staff chat.
    app.add_handler(CommandHandler("human", human_command))
    app.add_handler(CommandHandler("endchat", endchat_command, filters=filters.ChatType.PRIVATE))
    if config.staff_chat_id:
        staff = filters.Chat(config.staff_chat_id)
        app.add_handler(CommandHandler("done", done_command, filters=staff))
        app.add_handler(MessageHandler(staff & filters.TEXT & ~filters.COMMAND, on_staff_message))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(InlineQueryHandler(on_inline_query))
    # Files in a private chat: admins upload documents with them.
    app.add_handler(MessageHandler(filters.Document.ALL & filters.ChatType.PRIVATE, on_document))
    app.add_handler(
        MessageHandler(
            filters.PHOTO | filters.Sticker.ALL | filters.VOICE | filters.VIDEO | filters.Document.ALL | filters.AUDIO,
            on_non_text,
        )
    )
    app.add_error_handler(on_error)
    return app


GATE_PROMPT = "Hi! This bot is for invited people. Send the passphrase or your invite code to continue."


async def _delete_quietly(message) -> None:
    """Delete a message that held a passphrase. Best effort: the bot may not be allowed to delete in a group."""
    try:
        await message.delete()
    except Exception:
        pass


def _attempt_reply(result: dict) -> str:
    """What the person is told after a passphrase attempt."""
    if result.get("error"):
        return "Something went wrong saving access. Please try again in a moment."
    if result.get("ok"):
        admin = " You are an admin too (/help)." if result.get("role") == "admin" else ""
        return f"Access granted.{admin} Ask me anything about the documents."
    if result.get("locked"):
        return f"Too many wrong tries. Try again in {max(1, int(-(-result['locked'] // 60)))} min."
    if "left" in result:
        n = result["left"]
        return f"Wrong passphrase or code. {n} {'try' if n == 1 else 'tries'} left."
    return GATE_PROMPT


async def access_gate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs before every other handler (group -1). People without access are
    ignored: in a private chat the only thing the bot does is take a passphrase
    attempt (the message is deleted), and groups and button taps get nothing.
    Owners pass through, except the armed /passphrase prompt. Raising
    ApplicationHandlerStop ends the update here."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None:
        return
    message = update.effective_message
    text = message.text if message is not None else None
    private = message is not None and message.chat.type == "private"
    if is_owner(config, user.id):
        if private and text and not text.startswith("/") and access.is_armed(user.id):
            access.disarm(user.id)
            await _delete_quietly(message)
            try:
                await asyncio.to_thread(access.set_passphrase, text)
                reply = "Passphrase saved. People must send it to get access."
            except ValueError as exc:
                reply = f"Passphrase not saved: {exc}"
            except Exception as exc:
                log.warning("could not save the passphrase: %s", exc)
                reply = "Passphrase not saved: the database is unavailable. Try again."
            await _safe_reply(update, reply)
            raise ApplicationHandlerStop
        return
    if not access.enabled() or access.is_granted(user.id):
        return
    query = update.callback_query
    if query is not None:
        try:
            await query.answer("Send the passphrase first.")
        except Exception:
            pass
        raise ApplicationHandlerStop
    if not private or not text:
        raise ApplicationHandlerStop
    if access.passphrase_source() == "none" and not access.list_invites():
        await _safe_reply(update, "Access is not set up yet. Ask the owner for an invite code or to set a passphrase.")
    elif text.startswith("/"):
        await _safe_reply(update, GATE_PROMPT)
    else:
        # The attempt is never logged or answered as a question.
        name = name_of(user.first_name, user.last_name, user.username)
        try:
            result = await asyncio.to_thread(access.attempt, user.id, name, text)
        except Exception as exc:
            log.warning("could not save a grant: %s", exc)
            result = {"error": True}
        await _delete_quietly(message)
        await _safe_reply(update, _attempt_reply(result))
    raise ApplicationHandlerStop


async def passphrase_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/passphrase (owners, private chat): the next message becomes the new passphrase."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    if update.effective_chat is None or update.effective_chat.type != "private":
        await _safe_reply(update, "Send /passphrase in a private chat with me.")
        return
    access.arm(user.id)
    await _safe_reply(update, "Send the new passphrase now (at least 8 characters). I will delete your message.")


async def grants_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/grants (owners): the gate state and the people who have the passphrase."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    head = f"Gate: on. Passphrase: {access.passphrase_source()}." if access.enabled() else "Gate: off (ACCESS_GATE=off)."
    storage = "" if access.persistent() else " Grants are in memory only (no Postgres): they reset on restart."
    users = access.list_users()
    if not users:
        await _safe_reply(update, f"{head}{storage}\nNo one has been granted access yet.")
        return
    lines = [f"- {u.get('name') or 'no name'} (id {u['id']}), {u['role']}, since {str(u.get('at', ''))[:10]}" for u in users]
    await _safe_reply(update, f"{head}{storage}\n" + "\n".join(lines))


async def revoke_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/revoke <telegram id> (owners): remove a granted person."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    wanted = (context.args[0] if context.args else "").strip()
    if not wanted.isdigit():
        await _safe_reply(update, "Usage: /revoke <telegram id> (see /grants).")
        return
    try:
        removed = await asyncio.to_thread(access.revoke, wanted)
    except Exception as exc:
        await _safe_reply(update, f"Could not revoke: {exc}")
        return
    await _safe_reply(update, f"Access revoked for {wanted}." if removed else f"No granted person with id {wanted}.")


async def invite_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/invite [user|admin] (owners, private chat): a single-use code for one person, shown once."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    if update.effective_chat is None or update.effective_chat.type != "private":
        await _safe_reply(update, "Send /invite in a private chat with me, so the code stays private.")
        return
    role = "admin" if context.args and context.args[0].lower() == "admin" else "user"
    try:
        invite = await asyncio.to_thread(access.create_invite, role)
    except Exception as exc:
        await _safe_reply(update, f"Could not create a code: {exc}")
        return
    what = "admin (can also manage the documents)" if role == "admin" else "user (can ask questions)"
    await _safe_reply(
        update,
        f"Invite code for one person, role {what}:\n\n{invite['code']}\n\n"
        f"Works once, expires in {invite['hours']} h. Send it to them; they paste it here. Shown only now.",
    )


async def invites_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/invites (owners): unused codes (ids and expiry, never the codes)."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    invites = access.list_invites()
    if not invites:
        await _safe_reply(update, "No unused invite codes. Make one with /invite or /invite admin.")
        return
    lines = [f"- {i['id']}: {i['role']}, expires {str(i['expiresAt'])[:16].replace('T', ' ')} UTC" for i in invites]
    await _safe_reply(update, "Unused invite codes (codes are never shown again):\n" + "\n".join(lines) + "\nRevoke one: /revokeinvite <id>")


async def revokeinvite_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/revokeinvite <id> (owners): cancel an unused code."""
    access = context.application.bot_data.get("access")
    config = context.application.bot_data["config"]
    user = update.effective_user
    if access is None or user is None or not is_owner(config, user.id):
        return
    wanted = (context.args[0] if context.args else "").strip().lower()
    if len(wanted) != 8 or any(ch not in "0123456789abcdef" for ch in wanted):
        await _safe_reply(update, "Usage: /revokeinvite <id> (see /invites).")
        return
    try:
        removed = await asyncio.to_thread(access.revoke_invite, wanted)
    except Exception as exc:
        await _safe_reply(update, f"Could not revoke: {exc}")
        return
    await _safe_reply(update, f"Invite {wanted} revoked." if removed else f"No unused invite {wanted}.")


def _build_access(config: Config, persistence) -> Access:
    """The passphrase gate. Its list lives in Postgres when that is configured.
    A list that cannot be read stops start-up (fail closed; the host restarts the bot)."""
    store = getattr(persistence, "access_store", None) if persistence is not None else None
    access = Access(config, AccessBackend(store) if store is not None else None)
    access.load()
    if access.enabled():
        if not access.persistent():
            log.warning("Access gate: no Postgres configured, grants are kept in memory only.")
        if access.passphrase_source() == "none" and not access.list_invites():
            log.warning("Access gate: no passphrase set yet. Only owners can use the bot until one is set (/passphrase or ADMIN_PASSPHRASE).")
        log.info("Access gate on: %d granted person(s), passphrase %s.", len(access.list_users()), access.passphrase_source())
    return access


def _setup_persistence(config: Config):
    """Restore stored documents/logs onto the disk (before the index is built)
    and route log writes to the store. None when persistence is off."""
    persistence = build_persistence(
        config,
        log_files=lambda: current_log_files(
            config.questions_log, config.unanswered_log, config.feedback_log, config.escalation_log
        ),
    )
    if persistence is None:
        log.info("Persistence off: documents and logs live on this disk only (lost on redeploy if it is ephemeral).")
        return None
    summary = persistence.restore()
    log.info(
        "Persistence (%s): restored %d document(s), removed %d deleted, %d log file(s); logs %s.",
        persistence.store.label,
        summary["docs"],
        summary["removed"],
        summary["logs"],
        "saved" if persistence.logs_enabled else "not saved",
    )
    if persistence.logs_enabled:
        set_append_hook(persistence.mark_log)
    return persistence


def _apply_stored_settings(config: Config, persistence) -> None:
    """A group mode an admin set with /groupmode wins over GROUP_MODE."""
    if persistence is None:
        return
    mode = persistence.load_settings().get("group_mode")
    if mode in GROUP_MODES and mode != config.group_mode:
        log.info("Group mode %s (set by an admin) replaces %s from the environment.", mode, config.group_mode)
        config.group_mode = mode


def main() -> None:
    """Start the bot.

    Order: load .env and configuration, resolve paths, set up durable storage
    (restoring documents and logs if it is on), apply admin-saved settings,
    build the document index, then poll Telegram until stopped. On shutdown
    the logs are flushed to durable storage one last time.
    """
    load_dotenv(_REPO_ROOT / ".env")  # missing .env is fine (export vars instead)
    config = load_config()
    default_group_mode = config.group_mode
    _resolve_paths(config)
    # The documents the bot was deployed with, copied before stored documents are
    # restored: "Delete data > documents" puts them back.
    default_docs = snapshot_documents(config.docs_dir, (config.chroma_dir,))
    persistence = _setup_persistence(config)
    _apply_stored_settings(config, persistence)
    faq_bot = FAQBot(config)
    if not config.openai_api_key and not config.gemini_keys:
        log.warning("No GEMINI_API_KEYS or OPENAI_API_KEY — answering extractively from the documents.")
    elif config.gemini_keys:
        log.info(
            "LLM cascade: %d Gemini key(s), models %s%s.",
            len(config.gemini_keys),
            ", ".join(config.gemini_models),
            ", OpenAI last" if config.openai_api_key else "",
        )
    log.info(
        "Indexed %d chunks from %s (vector search: %s).",
        len(faq_bot.chunks),
        config.docs_dir,
        "on" if faq_bot.vector is not None else "off",
    )
    app = create_application(config, faq_bot, access=_build_access(config, persistence))
    app.bot_data["persistence"] = persistence
    app.bot_data["default_group_mode"] = default_group_mode
    app.bot_data["default_docs"] = default_docs
    log.info("Group mode: %s.", config.group_mode)
    log.info("Bot running.")
    # drop_pending_updates: after downtime, don't answer a stale backlog of
    # questions (each with an LLM call) — start fresh.
    try:
        if bot_mode(os.environ) == "webhook":
            # Free web hosts sleep when idle; Telegram calls the bot instead of the
            # bot polling. Updates queued while it slept are kept (see src/webhook.py).
            hook = webhook_settings(os.environ, config.bot_token)
            log.info("Webhook mode on port %d.", hook.port)
            app.run_webhook(
                listen=hook.listen,
                port=hook.port,
                url_path=hook.url_path,
                webhook_url=hook.webhook_url,
                secret_token=hook.secret_token,
                allowed_updates=ALLOWED_UPDATES,
                drop_pending_updates=hook.drop_pending,
            )
        else:
            app.run_polling(allowed_updates=ALLOWED_UPDATES, drop_pending_updates=True)
    finally:
        if persistence is not None:
            persistence.close()  # last log flush on shutdown


if __name__ == "__main__":
    main()
