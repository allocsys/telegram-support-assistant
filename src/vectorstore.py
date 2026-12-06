"""Optional vector index: chunk embeddings kept in one JSON file, ranked by cosine similarity.

Used only when an embedding provider is configured (see src/embeddings.py).
If the provider's package or key is missing, the caller falls back to keyword
retrieval (src/retrieval.py), which needs nothing.

Document sets here are small (FAQ-sized), so a brute-force search over a few
hundred vectors is instant and needs no database. The index is saved in
CHROMA_DIR (the name is kept from the old Chroma version so existing
environments keep working) and rebuilt only when the documents or the
embedding identity changed. A restart with unchanged docs reuses the saved
index instead of re-embedding everything.
"""
from __future__ import annotations

import json
import os

from .corpus import Chunk

INDEX_FILE = "index.json"


def vector_search_available(provider: str = "openai") -> bool:
    """True when the chosen provider can embed. Gemini needs nothing extra (plain
    HTTP); OpenAI needs the LangChain OpenAI package."""
    if provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings  # noqa: F401
        except ImportError:
            return False
    return True


def _dot(a: list[float], b: list[float]) -> float:
    """Dot product; equals cosine similarity because both vectors are unit length."""
    return sum(x * y for x, y in zip(a, b))


class VectorIndex:
    """On-disk index of the document chunks.

    embedder=None uses OpenAI embeddings (the original behaviour). Otherwise
    embedder is any object with embed_documents(), embed_query() and an
    `identity` string (see src/embeddings.py). The index is rebuilt only when
    the documents or that identity change, which is detected with a
    fingerprint saved inside the index file.
    """
    # The OpenAI embedding model is part of the index identity: a model change
    # must rebuild the index instead of reusing vectors from another model.
    EMBEDDING_MODEL = "text-embedding-3-small"

    def __init__(self, chroma_dir: str, model: str, api_key: str = "", embedder=None):
        """Open the saved index if there is one, with the chosen embeddings."""
        self._model = model
        if embedder is None:
            from langchain_openai import OpenAIEmbeddings

            self._embedding = OpenAIEmbeddings(model=self.EMBEDDING_MODEL, api_key=api_key)
            self.identity = self.EMBEDDING_MODEL
        else:
            self._embedding = embedder
            self.identity = embedder.identity
        self._dir = chroma_dir
        self._fingerprint: str | None = None
        self._items: list[dict] = []
        self._load()

    def _path(self) -> str:
        """Where the index file lives."""
        return os.path.join(self._dir, INDEX_FILE)

    def _load(self) -> None:
        """Read the saved index. A missing or damaged file means "no index", so the caller rebuilds."""
        try:
            with open(self._path(), encoding="utf-8") as f:
                data = json.load(f)
            items = data["items"]
            fingerprint = data["fingerprint"]
            if not isinstance(items, list) or not isinstance(fingerprint, str):
                raise ValueError("unexpected index layout")
        except (OSError, ValueError, KeyError, TypeError):
            self._fingerprint, self._items = None, []
            return
        self._fingerprint, self._items = fingerprint, items

    def rebuild(self, chunks: list[Chunk], fingerprint: str) -> None:
        """Embed the current chunks, replace the index and record the fingerprint.

        The stored fingerprint includes the embedding identity, so a provider or
        model change invalidates the index. The file is written to a temporary
        name and renamed, so a crash never leaves a half-written index.
        """
        vectors = self._embedding.embed_documents([c.text for c in chunks])
        if len(vectors) != len(chunks):
            raise ValueError(f"expected {len(chunks)} embeddings, got {len(vectors)}")
        items = []
        for chunk, vector in zip(chunks, vectors):
            item = {"text": chunk.text, "source": chunk.source, "vector": list(vector)}
            if chunk.page is not None:
                item["page"] = chunk.page
            items.append(item)
        stored = self.expected_fingerprint(fingerprint)
        os.makedirs(self._dir, exist_ok=True)
        tmp = self._path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"fingerprint": stored, "items": items}, f)
        os.replace(tmp, self._path())
        self._fingerprint, self._items = stored, items

    def current_fingerprint(self) -> str | None:
        """The fingerprint of the documents the saved index was built from, or None; used to skip needless re-embedding."""
        return self._fingerprint

    def expected_fingerprint(self, fingerprint: str) -> str:
        """The fingerprint the index should carry for these documents (includes the embedding identity)."""
        return f"{self.identity}:{fingerprint}"

    def search(self, question: str, top_k: int) -> list[Chunk]:
        """Return the top-k most similar chunks as Chunk objects, best first."""
        if not self._items or top_k <= 0:
            return []
        query = self._embedding.embed_query(question)
        ranked = sorted(self._items, key=lambda it: _dot(query, it["vector"]), reverse=True)
        return [
            Chunk(text=it["text"], source=it.get("source", "document"), page=it.get("page"))
            for it in ranked[:top_k]
        ]
