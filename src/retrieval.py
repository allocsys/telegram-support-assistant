"""Keyword retrieval over document chunks (no external service needed).

The tokenizer keeps Unicode letters and numbers, so Persian, Arabic, and
CJK questions match their documents instead of tokenizing to nothing.
Single Latin letters are dropped; single CJK characters are kept, since one
character is a full word there. Common function words in English, Persian,
and Arabic are treated as stopwords.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .corpus import Chunk

STOPWORDS = frozenset(
    """
    a an the is are was were be been do does did can could will would should
    how what when where why who which i you he she it we they my your his her
    its our their to of in on for with and or but at by from as am me us them
    this that there here please tell
    """.split()
    + "است این آن که را در به از با برای چیست چی".split()
    + "ما هو هي في من على إلى هل كيف".split()
)

_CJK = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase search words.

    Unicode is normalised (NFKC), punctuation removed and stopwords dropped;
    one-letter tokens are kept only for CJK, where one character is a word.
    """
    if not text:
        return []
    # NFKC folds compatibility forms (e.g. Arabic presentation forms, full-width).
    text = unicodedata.normalize("NFKC", text).lower()
    text = _NON_WORD.sub(" ", text)
    tokens: list[str] = []
    for token in text.split():
        if token in STOPWORDS:
            continue
        if len(token) > 1 or _CJK.search(token):
            tokens.append(token)
    return tokens


@dataclass
class Hit:
    """A retrieved chunk and its relevance score."""
    chunk: Chunk
    score: float  # 0..1, fraction of question tokens found in the chunk


def score_chunk(chunk_tokens: set[str], question_tokens: list[str]) -> float:
    """Share of the question's distinct words that appear in the chunk (0 to 1)."""
    unique = set(question_tokens)
    if not unique:
        return 0.0
    matched = sum(1 for t in unique if t in chunk_tokens)
    return matched / len(unique)


def search_chunks(
    chunks: list[Chunk],
    question: str,
    *,
    min_score: float = 0.25,
    top_k: int = 3,
) -> list[Hit]:
    """Rank chunks by question-token overlap; return the best, above threshold."""
    question_tokens = tokenize(question)
    if not question_tokens or not chunks:
        return []
    scored: list[Hit] = []
    for chunk in chunks:
        score = score_chunk(set(tokenize(chunk.text)), question_tokens)
        if score >= min_score:
            scored.append(Hit(chunk=chunk, score=score))
    scored.sort(key=lambda h: h.score, reverse=True)
    return scored[:top_k]
