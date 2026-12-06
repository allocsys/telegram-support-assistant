"""FAQBot: the retrieval + answering pipeline.

Loads the documents, builds the index, answers questions.

Retrieval strategy:
- When an embedding provider is configured, answers come from a
  persistent vector index (rebuilt only when the docs changed).
- Otherwise keyword retrieval over the chunks (no external service).

Either way, answers are grounded in the retrieved chunks: the LLM may only
use them, and without an LLM the best chunk is returned verbatim. When
nothing matches, the answer is UNKNOWN_REPLY — never an invention.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import threading

from .answer import Answer, answer_question, make_chat
from .cache import AnswerCache
from .config import Config
from .corpus import Chunk, fingerprint, load_documents, split_chunks
from .embedding import make_embedder
from .embeddings import GeminiEmbedder, resolve_provider
from .limiter import LLMLimiter
from .llm import build_chat
from .memory import is_follow_up
from .retrieval import Hit, search_chunks
from .semantic import SemanticCache
from .vectorstore import VectorIndex, vector_search_available

log = logging.getLogger(__name__)


def _top_chunk_id(hits: list[Hit]) -> str | None:
    """A short id for the best retrieved chunk (None without hits); the semantic
    cache only reuses an answer when both questions retrieve the same chunk."""
    if not hits:
        return None
    return hashlib.sha1(hits[0].chunk.text.encode("utf-8", "replace")).hexdigest()[:16]


class FAQBot:
    """The question-answering engine: documents -> chunks -> retrieval -> answer.

    Holds the loaded chunks, the optional vector index, the answer cache and
    the LLM (Gemini cascade, OpenAI, or none = extractive mode) behind a
    concurrency limiter. answer() is synchronous; answer_async() runs it in a
    thread so the Telegram event loop is never blocked.
    """
    def __init__(self, config: Config):
        """Wire up the cache, LLM chat function and limiter from the config, then load the documents."""
        self.config = config
        self.chunks: list[Chunk] = []
        self.docs_fingerprint = ""
        self.vector: VectorIndex | None = None
        self.cache = AnswerCache(config.cache_ttl_seconds, config.cache_max_entries)
        # Paraphrases of answered questions reuse the stored answer. Needs a
        # Gemini key for embeddings; without one this stays off.
        self.semantic: SemanticCache | None = None
        self.embedder = None
        if config.semantic_cache and config.gemini_keys:
            self.semantic = SemanticCache(
                config.cache_ttl_seconds, config.cache_max_entries, config.semantic_threshold
            )
            self.embedder = make_embedder(gemini_keys=config.gemini_keys, model=config.embedding_model)
        # Gemini free tier first, OpenAI last; None without a Gemini key, which
        # keeps the original OpenAI-only behaviour inside answer_question.
        self.cascade_chat = build_chat(config)
        # Every LLM call (cascade or OpenAI-only) runs inside one of these
        # slots; a burst waits briefly, then gets the verbatim chunk.
        self.limiter = LLMLimiter(
            max_concurrent=config.llm_max_concurrent,
            queue_limit=config.llm_queue_limit,
            queue_wait_s=config.llm_queue_wait_ms / 1000,
        )
        self._openai_chat = None
        self._openai_lock = threading.Lock()
        self.reload()

    # -- loading ---------------------------------------------------------
    def reload(self) -> int:
        """Re-read the documents and rebuild the index. Returns chunk count."""
        docs = load_documents(self.config.docs_dir)
        if not docs:
            raise ValueError(
                f"No readable documents in {self.config.docs_dir!r} "
                "(add .md/.txt/.docx/.pdf files, or copy data/faq.example.md)"
            )
        self.chunks = split_chunks(docs, self.config.chunk_chars, self.config.chunk_overlap)
        # Fingerprint covers the documents only — not the logs (which grow
        # with every answered question) and not the vector index itself.
        self.docs_fingerprint = fingerprint(
            self.config.docs_dir, exclude_dirs=(self.config.chroma_dir,)
        )
        self.cache.clear()
        if self.semantic is not None:
            self.semantic.clear()
        self._maybe_build_vector()
        return len(self.chunks)

    def _maybe_build_vector(self) -> None:
        """Build or reuse the vector index when possible; else stay keyword-only."""
        self.vector = None
        provider = resolve_provider(
            self.config.embedding_provider,
            bool(self.config.openai_api_key),
            bool(self.config.gemini_keys),
        )
        if provider is None:
            return
        if not vector_search_available(provider):
            return
        try:
            if provider == "gemini":
                embedder = GeminiEmbedder(self.config.gemini_keys)
                index = VectorIndex(self.config.chroma_dir, self.config.openai_model, "", embedder=embedder)
            else:
                index = VectorIndex(self.config.chroma_dir, self.config.openai_model, self.config.openai_api_key)
            if index.current_fingerprint() != index.expected_fingerprint(self.docs_fingerprint):
                index.rebuild(self.chunks, self.docs_fingerprint)
            self.vector = index
            log.info("Vector search on (%s, %d chunks).", provider, len(self.chunks))
        except Exception as exc:
            # Vector search is an optimization, never a hard dependency —
            # but log it, so a broken index doesn't fail silently.
            log.warning("Vector index unavailable, using keyword retrieval: %s", exc)
            self.vector = None

    def _llm_configured(self) -> bool:
        """True when an LLM (the Gemini cascade or OpenAI) will judge the excerpts."""
        return self.cascade_chat is not None or bool(self.config.openai_api_key)

    # -- retrieval -------------------------------------------------------
    def retrieve(self, question: str) -> list[Hit]:
        """Find the chunks most relevant to a question.

        With a vector index: in LLM mode its ranking is trusted (semantic matches
        often share no words, and the LLM judges relevance); in extractive mode the
        keyword score floor is applied too, because the best chunk is sent
        verbatim and must not be off-topic. Any vector error falls back to plain
        keyword search.
        """
        if self.vector is not None:
            try:
                chunks = self.vector.search(question, self.config.top_k)
                if chunks:
                    if self._llm_configured():
                        # LLM mode: trust the vector ranking — semantic
                        # matches are precisely the ones with no literal
                        # token overlap, and the LLM judges relevance
                        # against the excerpts before answering.
                        return [Hit(chunk=c, score=0.5) for c in chunks]
                    # Extractive mode: the best chunk is returned verbatim,
                    # so the keyword floor keeps off-topic chunks out.
                    hits = search_chunks(
                        chunks, question, min_score=self.config.min_score, top_k=self.config.top_k
                    )
                    if hits:
                        return hits
            except Exception:
                pass  # Fall through to keyword retrieval.
        return search_chunks(
            self.chunks, question, min_score=self.config.min_score, top_k=self.config.top_k
        )

    # -- answering -------------------------------------------------------
    @staticmethod
    def _cache_key(question: str, previous: dict | None) -> str:
        """Cache key for `question`. A follow-up includes the previous
        question (the same words after a different exchange may need a
        different answer). The separator must survive cache.normalize(),
        which collapses all whitespace to single spaces — a plain "\\n"
        would collide a standalone compound question with a follow-up key."""
        if is_follow_up(question, previous):
            return f"{previous['question']}\x00{question}"
        return question

    def _default_chat(self):
        """The chat to use when the caller passes none: the Gemini cascade, else
        a cached OpenAI client. None means extractive mode."""
        if self.cascade_chat is not None:
            return self.cascade_chat
        if not self.config.openai_api_key:
            return None
        with self._openai_lock:
            if self._openai_chat is None:
                try:
                    client = make_chat(
                        self.config.openai_model,
                        self.config.openai_api_key,
                        self.config.openai_max_retries,
                    )
                except Exception as exc:  # langchain missing etc.: stay extractive
                    log.warning("OpenAI client unavailable, answering extractively: %s", exc)
                    return None

                def invoke(prompt: str) -> str:
                    msg = client.invoke(prompt)
                    return msg.content if isinstance(msg.content, str) else str(msg.content)

                self._openai_chat = invoke
            return self._openai_chat

    def llm_busy(self, question: str, previous: dict | None = None) -> bool:
        """True when answering `question` would have to wait for an LLM slot
        (not cached, an LLM is configured, and every slot is taken)."""
        if self.cache.peek(self._cache_key(question, previous)):
            return False
        if self.cascade_chat is None and not self.config.openai_api_key:
            return False
        return self.limiter.is_saturated()

    def is_cached(self, question: str, previous: dict | None = None) -> bool:
        """True when `question` would be answered straight from the answer cache
        (no retrieval, no LLM call), so a menu can skip its "looking it up" note."""
        return bool(self.cache.peek(self._cache_key(question, previous)))

    def answer(self, question: str, *, chat=None, previous: dict | None = None) -> Answer:
        """Synchronous answer (LLM calls run in a thread by the caller).

        previous: the user's last exchange {"question", "answer"} or None.
        A follow-up question is answered in that context: the cache key
        includes the previous question, and the LLM prompt carries the
        previous question. Retrieval retries with the previous question
        added only when an LLM is available to judge whether the excerpts
        cover the question — in extractive mode there is no judge, so
        returning the previous topic's chunk verbatim would answer a
        question the documents don't cover.
        """
        follow_up = is_follow_up(question, previous)
        cache_key = self._cache_key(question, previous)
        cached = self.cache.get(cache_key)
        if cached is not None:
            # A cache hit answers without another retrieval — with vector
            # search on, a retrieval here would be a paid embedding call.
            text, mode, source = cached
            return Answer(text=text, mode=mode, hits=[], source=source)
        hits = self.retrieve(question)
        if chat is None:
            chat = self._default_chat()
        if chat is not None:
            chat = self.limiter.wrap(chat)
        llm_available = chat is not None
        if not hits and follow_up and llm_available:
            hits = self.retrieve(f"{previous['question']} {question}")
        # Semantic cache: a paraphrase of an answered question reuses that
        # answer. Only for standalone questions that have retrieved chunks and
        # an LLM to spare; an embedding failure just skips this step.
        vector = None
        top_id = _top_chunk_id(hits)
        if self.semantic is not None and llm_available and not follow_up and top_id is not None:
            vector = self.embedder(question)
            if vector is not None:
                match = self.semantic.find(vector, top_id)
                if match.answer is not None:
                    log.info("[semantic] hit (similarity %.3f), LLM call saved", match.score)
                    text, mode, source = match.answer
                    self.cache.put(cache_key, text, mode, source)
                    return Answer(text=text, mode=mode, hits=hits, source=source)
                log.info("[semantic] miss (best similarity %.3f)", match.score)
        result = answer_question(
            hits=hits,
            question=question,
            unknown_reply=self.config.unknown_reply,
            show_sources=self.config.show_sources,
            chat=chat,
            llm_available=llm_available,
            model=self.config.openai_model,
            api_key="",  # the chat above already carries the OpenAI client
            previous=previous if follow_up else None,
        )
        self.cache.put(cache_key, result.text, result.mode, result.source)
        if vector is not None and result.mode == "llm":
            self.semantic.put(vector, top_id, result.text, result.mode, result.source)
        return result

    async def answer_async(self, question: str, previous: dict | None = None) -> Answer:
        """Answer without blocking the bot's event loop (LLM I/O in a thread)."""
        return await asyncio.to_thread(self.answer, question, previous=previous)

    def question_list(self, n: int = 8) -> list[str]:
        """The documents' own section headings (## ...), for the question
        buttons and /start. Empty when the docs have no headings (e.g. plain
        .txt/.docx/.pdf guides)."""
        questions: list[str] = []
        for chunk in self.chunks:
            for line in chunk.text.splitlines():
                if line.startswith("## "):
                    q = line[3:].strip()
                    if q and q not in questions:
                        questions.append(q)
                if len(questions) >= n:
                    break
            if len(questions) >= n:
                break
        return questions

    def sample_questions(self, n: int = 5) -> str:
        """A short "I can answer things like:" list for /start."""
        questions = self.question_list(n)
        if not questions:
            return ""
        return "\n\nI can answer things like:\n" + "\n".join(f"• {q}" for q in questions)
