"""Configuration: read from the environment, validated once at startup.

BOT_TOKEN is required. OPENAI_API_KEY and GEMINI_API_KEYS are optional —
without either the bot runs in extractive mode (returns the best matching
document chunk verbatim). GEMINI_API_KEYS (comma-separated, one per Google
project) enables the free-tier cascade, with OpenAI as the last fallback.
ADMIN_IDS is a comma-separated list of Telegram user ids; when empty, admin
commands (/reload, /stats) refuse everyone (closed by default).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from src.orders import DEFAULT_TIMEOUT as ORDER_TIMEOUT_DEFAULT, build_adapter


def _invite_hours(raw) -> int:
    """INVITE_HOURS: how long a single-use invite code works, 1-720 hours (default 24)."""
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return 24
    return min(720, max(1, value)) if value else 24


def _parse_ids(raw: str) -> set[int]:
    """Parse a comma-separated list of Telegram user ids; a non-numeric entry is a configuration error."""
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError:
            raise ValueError(f"ADMIN_IDS contains a non-numeric id: {part!r}")
    return ids


def _env_text(raw: str | None) -> str:
    """Client-editable text: "\\n" starts a new line (handy where the host's
    env editor is single-line); empty -> "" (the caller's default)."""
    return (raw or "").replace("\\n", "\n").strip()


# Group messages the bot answers (GROUP_MODE; admins can change it live with
# /groupmode): only @mentions/replies (mention), those plus any message with
# a '?' (questions, the default), or every message (all).
GROUP_MODES = ("mention", "questions", "all")
DEFAULT_GROUP_MODE = "questions"


def _parse_list(raw: str) -> list[str]:
    """Split a comma-separated setting into trimmed, non-empty items."""
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_float(raw: str, name: str, default: float) -> float:
    """Read a float setting; empty means the default, a bad value names the setting in the error."""
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}")


def _parse_int(raw: str, name: str, default: int) -> int:
    """Read an integer setting; empty means the default, a bad value names the setting in the error."""
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}")


@dataclass
class PersistConfig:
    """Durable storage for hosts with an ephemeral disk (see src/persist.py)."""

    backends: list[str] = field(default_factory=list)  # [], ["postgres"], ["github"] or both
    database_url: str = ""
    github_repo: str = ""  # "owner/name"
    github_token: str = ""
    github_branch: str = "main"
    github_path: str = "bot-data/docs-rag"
    namespace: str = "telegram-docs-rag-bot"
    logs: bool = True
    flush_seconds: int = 60


def _load_persist(env) -> PersistConfig:
    """PERSIST=postgres | github | postgres,github | off.

    Unset: Postgres when DATABASE_URL is set, else GitHub when
    PERSIST_GITHUB_REPO and PERSIST_GITHUB_TOKEN are set, else off (plain
    files). Logs hold users' raw questions: they are saved to Postgres by
    default but to GitHub only with PERSIST_LOGS=true.
    """
    repo = (env.get("PERSIST_GITHUB_REPO") or "").strip()
    token = (env.get("PERSIST_GITHUB_TOKEN") or "").strip()
    branch = (env.get("PERSIST_GITHUB_BRANCH") or "").strip() or "main"
    path = (env.get("PERSIST_GITHUB_PATH") or "").strip().strip("/") or "bot-data/docs-rag"
    database_url = (env.get("DATABASE_URL") or "").strip()
    raw = (env.get("PERSIST") or "").strip().lower()
    if not raw:
        backends = ["postgres"] if database_url else (["github"] if repo and token else [])
    elif raw in ("off", "none", "false", "0"):
        backends = []
    else:
        backends = list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))
        for name in backends:
            if name not in ("postgres", "github"):
                raise ValueError(f"PERSIST must be postgres, github, postgres,github or off, got {raw!r}")
    if "postgres" in backends and not database_url:
        raise ValueError("PERSIST=postgres needs DATABASE_URL")
    if "github" in backends:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError('PERSIST=github needs PERSIST_GITHUB_REPO as "owner/name"')
        if not token:
            raise ValueError(
                "PERSIST=github needs PERSIST_GITHUB_TOKEN (a token with Contents: read and write on that repository)"
            )
    logs_raw = (env.get("PERSIST_LOGS") or "").strip().lower()
    logs = logs_raw in ("1", "true", "yes", "on") if logs_raw else "github" not in backends
    # GitHub makes a commit per save, so it flushes logs less often.
    flush_seconds = _parse_int(
        env.get("PERSIST_FLUSH_SECONDS") or "", "PERSIST_FLUSH_SECONDS", 600 if "github" in backends else 60
    )
    if not 5 <= flush_seconds <= 86400:
        raise ValueError(f"PERSIST_FLUSH_SECONDS must be between 5 and 86400, got {flush_seconds}")
    return PersistConfig(
        backends=backends,
        database_url=database_url,
        github_repo=repo,
        github_token=token,
        github_branch=branch,
        github_path=path,
        namespace=(env.get("PERSIST_NAMESPACE") or "").strip() or "telegram-docs-rag-bot",
        logs=logs,
        flush_seconds=flush_seconds,
    )


@dataclass
class Config:
    """Every setting the bot uses, with its default. Built by load_config() from
    environment variables (see .env.example for what each one does).
    """
    bot_token: str
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_keys: list[str] = field(default_factory=list)
    gemini_models: list[str] = field(default_factory=list)
    docs_dir: str = "data"
    unknown_reply: str = "I'm not sure — that isn't in the documents I have."
    admin_ids: set[int] = field(default_factory=set)
    min_score: float = 0.25
    top_k: int = 3
    chunk_chars: int = 800
    chunk_overlap: int = 120
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 200
    show_sources: bool = True
    questions_log: str = "data/questions.log"
    unanswered_log: str = "data/unanswered.log"
    feedback_log: str = "data/feedback.log"
    chroma_dir: str = "data/chroma"
    # Bot intro ("What can this bot do?" above Start) and profile line.
    # Empty -> built-in default from src/bot_menu.py.
    bot_description: str = ""
    bot_short_description: str = ""
    # LLM burst protection: at most llm_max_concurrent calls at once, up to
    # llm_queue_limit more wait (max llm_queue_wait_ms each); past that the
    # best document chunk is returned verbatim.
    llm_max_concurrent: int = 4
    llm_queue_limit: int = 20
    llm_queue_wait_ms: int = 25000
    # How many Telegram updates are processed at once, so one slow answer
    # does not block everyone else.
    concurrent_updates: int = 16
    # Extra attempts the OpenAI client makes on 429/5xx (exponential backoff
    # with jitter, built into the openai SDK).
    openai_max_retries: int = 2
    # Durable storage for documents and logs (off unless configured).
    persist: PersistConfig = field(default_factory=PersistConfig)
    # Group messages the bot answers; @mentions and replies are always
    # answered. questions (default) adds any message with a '?', all adds
    # every message, mention adds nothing. Admins change it with /groupmode.
    group_mode: str = DEFAULT_GROUP_MODE
    # Longest scanned PDF (pages) that admin upload will OCR with Gemini; 0 = off.
    ocr_max_pages: int = 30
    # Semantic answer cache: a paraphrase of an answered question reuses the
    # stored answer (no LLM call). Needs a Gemini key (embeddings); the model
    # is the embedding model, the threshold the minimum cosine similarity.
    semantic_cache: bool = True
    semantic_threshold: float = 0.90
    embedding_model: str = "gemini-embedding-001"
    # Vector search for documents: auto (OpenAI if its key is set, else Gemini),
    # openai, gemini, or off (keyword search only). See src/embeddings.py.
    embedding_provider: str = "auto"
    # Passphrase gate (see src/access.py): ACCESS_GATE=off disables it;
    # ADMIN_PASSPHRASE is the fallback when none is saved from Telegram.
    access_gate: bool = True
    admin_passphrase: str = ""
    invite_hours: int = 24
    # Live-agent handoff (see src/handoff.py): the staff group or channel chat id
    # (STAFF_CHAT_ID, usually negative); 0 = handoff off. The escalation log holds
    # the transcript of every handed-off chat.
    staff_chat_id: int = 0
    escalation_log: str = "data/escalations.log"
    # Order status lookup (see src/orders.py): ORDER_SOURCE is a .json/.csv file or an
    # http(s) URL with {id}; empty = off. Lookups are limited per person.
    order_source: str = ""
    order_api_token: str = ""
    order_timeout: float = ORDER_TIMEOUT_DEFAULT
    order_rate_seconds: float = 3.0
    order_daily_limit: int = 20


def _parse_provider(raw: str) -> str:
    """EMBEDDING_PROVIDER: auto (the default), openai, gemini or off."""
    value = (raw or "").strip().lower() or "auto"
    if value not in ("auto", "openai", "gemini", "off"):
        raise ValueError(f"EMBEDDING_PROVIDER must be auto, openai, gemini or off, got {raw!r}")
    return value


def load_config(env: dict | None = None) -> Config:
    """Build a Config from environment variables (os.environ by default).

    BOT_TOKEN is required. Numbers and choices are validated here so a typo
    fails at start-up with a message naming the setting, not later in the
    middle of answering a question.
    """
    env = os.environ if env is None else env
    token = (env.get("BOT_TOKEN") or "").strip()
    if not token:
        raise ValueError("BOT_TOKEN is required (get it from @BotFather)")
    # A whitespace-only UNKNOWN_REPLY would send an empty message (Telegram
    # 400), so it falls back to the default like an unset one.
    unknown_reply = (env.get("UNKNOWN_REPLY") or "").strip() or Config.unknown_reply
    min_score = _parse_float(env.get("MIN_SCORE") or "", "MIN_SCORE", 0.25)
    if not 0 < min_score <= 1:
        raise ValueError(f"MIN_SCORE must be between 0 and 1 (exclusive of 0), got {min_score}")
    top_k = _parse_int(env.get("TOP_K") or "", "TOP_K", 3)
    if top_k < 1:
        raise ValueError(f"TOP_K must be at least 1, got {top_k}")
    chunk_chars = _parse_int(env.get("CHUNK_CHARS") or "", "CHUNK_CHARS", 800)
    if chunk_chars <= 0:
        raise ValueError(f"CHUNK_CHARS must be positive, got {chunk_chars}")
    chunk_overlap = _parse_int(env.get("CHUNK_OVERLAP") or "", "CHUNK_OVERLAP", 120)
    if not 0 <= chunk_overlap < chunk_chars:
        raise ValueError(f"CHUNK_OVERLAP must be between 0 and CHUNK_CHARS, got {chunk_overlap}")
    cache_ttl = _parse_int(env.get("CACHE_TTL_SECONDS") or "", "CACHE_TTL_SECONDS", 3600)
    if cache_ttl < 0:
        raise ValueError(f"CACHE_TTL_SECONDS must be at least 0, got {cache_ttl}")
    cache_max = _parse_int(env.get("CACHE_MAX_ENTRIES") or "", "CACHE_MAX_ENTRIES", 200)
    if cache_max < 1:
        raise ValueError(f"CACHE_MAX_ENTRIES must be at least 1, got {cache_max}")
    # Model IDs change over time, so they are env-overridable; a retired ID
    # (404) is skipped automatically by the cascade. Free-tier order: the two
    # Flash-Lite models first (about 500 requests/day each, 15/min), then the
    # Flash models (about 20 requests/day each) as a quality backup. Aliases
    # such as gemini-3.7-flash share the quota of the model they route to.
    gemini_keys = _parse_list(env.get("GEMINI_API_KEYS") or env.get("GEMINI_API_KEY") or "")
    gemini_primary = (env.get("GEMINI_MODEL") or "").strip() or "gemini-3.5-flash-lite"
    gemini_fallbacks = _parse_list(
        env.get("GEMINI_FALLBACK_MODELS")
        or "gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.6-flash"
    )
    gemini_models = [gemini_primary] + [m for m in gemini_fallbacks if m != gemini_primary]
    llm_max_concurrent = _parse_int(env.get("LLM_MAX_CONCURRENT") or "", "LLM_MAX_CONCURRENT", 4)
    if llm_max_concurrent < 1:
        raise ValueError(f"LLM_MAX_CONCURRENT must be at least 1, got {llm_max_concurrent}")
    llm_queue_limit = _parse_int(env.get("LLM_QUEUE_LIMIT") or "", "LLM_QUEUE_LIMIT", 20)
    if llm_queue_limit < 0:
        raise ValueError(f"LLM_QUEUE_LIMIT must be at least 0, got {llm_queue_limit}")
    llm_queue_wait_ms = _parse_int(env.get("LLM_QUEUE_WAIT_MS") or "", "LLM_QUEUE_WAIT_MS", 25000)
    if llm_queue_wait_ms < 0:
        raise ValueError(f"LLM_QUEUE_WAIT_MS must be at least 0, got {llm_queue_wait_ms}")
    concurrent_updates = _parse_int(env.get("CONCURRENT_UPDATES") or "", "CONCURRENT_UPDATES", 16)
    if concurrent_updates < 1:
        raise ValueError(f"CONCURRENT_UPDATES must be at least 1, got {concurrent_updates}")
    openai_max_retries = _parse_int(env.get("OPENAI_MAX_RETRIES") or "", "OPENAI_MAX_RETRIES", 2)
    if openai_max_retries < 0:
        raise ValueError(f"OPENAI_MAX_RETRIES must be at least 0, got {openai_max_retries}")
    group_mode = (env.get("GROUP_MODE") or "").strip().lower() or DEFAULT_GROUP_MODE
    if group_mode not in GROUP_MODES:
        raise ValueError(f"GROUP_MODE must be mention, questions or all, got {group_mode!r}")
    ocr_max_pages = _parse_int(env.get("OCR_MAX_PAGES") or "", "OCR_MAX_PAGES", 30)
    if ocr_max_pages < 0:
        raise ValueError(f"OCR_MAX_PAGES must be at least 0, got {ocr_max_pages}")
    semantic_threshold = _parse_float(
        env.get("SEMANTIC_CACHE_THRESHOLD") or "", "SEMANTIC_CACHE_THRESHOLD", Config.semantic_threshold
    )
    if not 0.5 <= semantic_threshold <= 1:
        raise ValueError(f"SEMANTIC_CACHE_THRESHOLD must be between 0.5 and 1, got {semantic_threshold}")
    order_source = (env.get("ORDER_SOURCE") or "").strip()
    order_api_token = (env.get("ORDER_API_TOKEN") or "").strip()
    order_timeout = _parse_float((env.get("ORDER_TIMEOUT") or "").strip(), "ORDER_TIMEOUT", ORDER_TIMEOUT_DEFAULT)
    if not 0.5 <= order_timeout <= 10:
        raise ValueError(f"ORDER_TIMEOUT must be between 0.5 and 10 seconds, got {order_timeout}")
    order_daily_limit = _parse_int((env.get("ORDER_DAILY_LIMIT") or "").strip(), "ORDER_DAILY_LIMIT", 20)
    if order_daily_limit < 1:
        raise ValueError(f"ORDER_DAILY_LIMIT must be at least 1, got {order_daily_limit}")
    build_adapter(order_source, order_api_token, order_timeout)  # a bad ORDER_SOURCE fails here, at start-up
    return Config(
        bot_token=token,
        openai_api_key=(env.get("OPENAI_API_KEY") or "").strip(),
        openai_model=(env.get("OPENAI_MODEL") or "gpt-4o-mini").strip(),
        gemini_keys=gemini_keys,
        gemini_models=gemini_models,
        docs_dir=(env.get("DOCS_DIR") or "data").strip(),
        unknown_reply=unknown_reply,
        admin_ids=_parse_ids(env.get("ADMIN_IDS") or ""),
        min_score=min_score,
        top_k=top_k,
        chunk_chars=chunk_chars,
        chunk_overlap=chunk_overlap,
        cache_ttl_seconds=cache_ttl,
        cache_max_entries=cache_max,
        show_sources=(env.get("SHOW_SOURCES") or "true").strip().lower() not in ("0", "false", "no"),
        questions_log=(env.get("QUESTIONS_LOG") or "data/questions.log").strip(),
        unanswered_log=(env.get("UNANSWERED_LOG") or "data/unanswered.log").strip(),
        feedback_log=(env.get("FEEDBACK_LOG") or "data/feedback.log").strip(),
        chroma_dir=(env.get("CHROMA_DIR") or "data/chroma").strip(),
        bot_description=_env_text(env.get("BOT_DESCRIPTION")),
        bot_short_description=_env_text(env.get("BOT_SHORT_DESCRIPTION")),
        llm_max_concurrent=llm_max_concurrent,
        llm_queue_limit=llm_queue_limit,
        llm_queue_wait_ms=llm_queue_wait_ms,
        concurrent_updates=concurrent_updates,
        openai_max_retries=openai_max_retries,
        persist=_load_persist(env),
        group_mode=group_mode,
        ocr_max_pages=ocr_max_pages,
        semantic_cache=(env.get("SEMANTIC_CACHE") or "on").strip().lower() not in ("off", "0", "false", "no"),
        semantic_threshold=semantic_threshold,
        embedding_model=(env.get("EMBEDDING_MODEL") or "").strip() or Config.embedding_model,
        embedding_provider=_parse_provider(env.get("EMBEDDING_PROVIDER") or ""),
        access_gate=(env.get("ACCESS_GATE") or "on").strip().lower() not in ("off", "0", "false", "no"),
        admin_passphrase=(env.get("ADMIN_PASSPHRASE") or "").strip(),
        invite_hours=_invite_hours(env.get("INVITE_HOURS")),
        staff_chat_id=_parse_int((env.get("STAFF_CHAT_ID") or "").strip(), "STAFF_CHAT_ID", 0),
        escalation_log=(env.get("ESCALATION_LOG") or "data/escalations.log").strip(),
        order_source=order_source,
        order_api_token=order_api_token,
        order_timeout=order_timeout,
        order_daily_limit=order_daily_limit,
    )
