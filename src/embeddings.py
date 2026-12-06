"""Embedding providers for the vector index (src/vectorstore.py).

Two providers, chosen with EMBEDDING_PROVIDER:
  - openai: LangChain OpenAIEmbeddings (text-embedding-3-small), needs OPENAI_API_KEY.
  - gemini: Google gemini-embedding-001 over plain HTTP (stdlib only), needs GEMINI_API_KEYS.

Document chunks are embedded as RETRIEVAL_DOCUMENT and questions as
RETRIEVAL_QUERY, which is the task pairing Google recommends for search.
Vectors are unit length, so the index's dot-product ranking matches cosine similarity.

Every failure raises EmbeddingError. The caller (src/rag.py) catches it and
falls back to keyword retrieval, so an embedding outage never blocks an answer.
The semantic answer cache (src/embedding.py) is separate and unaffected.
"""
from __future__ import annotations

import json
import math

from .llm import GEMINI_API, _urllib_post

PROVIDERS = ("auto", "openai", "gemini", "off")
GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_DIMENSIONS = 768  # the default is 3072; 768 is plenty for FAQ-sized documents
GEMINI_BATCH = 100       # documents per batchEmbedContents call
GEMINI_TIMEOUT_S = 30.0


class EmbeddingError(Exception):
    """An embedding call failed. The message says why; callers fall back to keyword search."""


def resolve_provider(setting: str, has_openai_key: bool, has_gemini_keys: bool) -> str | None:
    """Which provider to use: "openai", "gemini", or None (keyword search only).

    auto (the default) keeps existing OpenAI deployments on OpenAI and gives
    Gemini-only deployments vector search too.
    """
    setting = (setting or "auto").strip().lower()
    if setting == "off":
        return None
    if setting == "openai":
        return "openai" if has_openai_key else None
    if setting == "gemini":
        return "gemini" if has_gemini_keys else None
    if has_openai_key:
        return "openai"
    if has_gemini_keys:
        return "gemini"
    return None


def _unit(values: list[float]) -> list[float]:
    """Scale a vector to length 1. Raises EmbeddingError on an empty or zero vector."""
    norm = math.sqrt(sum(v * v for v in values))
    if not values or norm == 0:
        raise EmbeddingError("Gemini returned an empty embedding")
    return [v / norm for v in values]


class GeminiEmbedder:
    """Gemini embeddings for the vector index: embed_documents() and embed_query(),
    the two methods src/vectorstore.py calls.

    Keys are tried in order; the first that answers wins. If every key fails,
    EmbeddingError is raised with the last reason.
    """

    def __init__(self, api_keys: list[str], model: str = GEMINI_EMBED_MODEL,
                 dimensions: int = GEMINI_DIMENSIONS, http_post=_urllib_post,
                 timeout_s: float = GEMINI_TIMEOUT_S):
        """Keep the keys and settings; no network call happens until something is embedded."""
        if not api_keys:
            raise EmbeddingError("no Gemini API key configured")
        self._keys = list(api_keys)
        self._model = model
        self._dims = dimensions
        self._post = http_post
        self._timeout = timeout_s
        # The index identity: a model or dimension change must rebuild the index.
        self.identity = f"gemini:{model}:{dimensions}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks, in batches of GEMINI_BATCH, as RETRIEVAL_DOCUMENT."""
        out: list[list[float]] = []
        for start in range(0, len(texts), GEMINI_BATCH):
            out.extend(self._batch(texts[start:start + GEMINI_BATCH], "RETRIEVAL_DOCUMENT"))
        return out

    def embed_query(self, text: str) -> list[float]:
        """Embed one question as RETRIEVAL_QUERY."""
        return self._batch([text], "RETRIEVAL_QUERY")[0]

    def _batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        """One batchEmbedContents call; tries each key until one returns one vector per text."""
        if not texts:
            return []
        body = {
            "requests": [
                {
                    "model": f"models/{self._model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": self._dims,
                }
                for t in texts
            ]
        }
        url = f"{GEMINI_API}/models/{self._model}:batchEmbedContents"
        payload = json.dumps(body)
        last = "no attempt made"
        for key in self._keys:
            headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
            try:
                status, raw = self._post(url, headers, payload, self._timeout)
            except OSError as exc:  # network error or timeout
                last = f"network error: {exc}"
                continue
            if not 200 <= status < 300:
                last = f"HTTP {status}: {raw[:200]}"
                continue
            try:
                data = json.loads(raw)
                vectors = [_unit([float(v) for v in e["values"]]) for e in data["embeddings"]]
            except (ValueError, KeyError, TypeError) as exc:
                last = f"unexpected reply: {exc}"
                continue
            if len(vectors) != len(texts):
                last = f"expected {len(texts)} embeddings, got {len(vectors)}"
                continue
            return vectors
        raise EmbeddingError(f"Gemini embedding failed for every key ({last})")
