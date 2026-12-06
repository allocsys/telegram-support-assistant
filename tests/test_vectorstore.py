"""Vector index tests: ranking, persistence, fingerprints. Stdlib only, no network."""
import json
import os
import sys
import tempfile
import unittest
from types import ModuleType
from unittest import mock

from src.corpus import Chunk


class FakeEmbedder:
    """Maps a few words to fixed unit vectors so the ranking is predictable."""
    identity = "fake:1"
    VECTORS = {"hours": [1.0, 0.0], "returns": [0.0, 1.0]}

    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text):
        for word, vec in self.VECTORS.items():
            if word in text.lower():
                return vec
        return [0.7071, 0.7071]

    def embed_documents(self, texts):
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeOpenAIEmbeddings:
    def __init__(self, model, api_key):
        self.model = model

    def embed_documents(self, texts):
        return [[0.1] * 4 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 4


CHUNKS = [
    Chunk(text="Returns within 14 days.", source="guide.pdf", page=3),
    Chunk(text="Opening hours are 9am to 6pm.", source="faq.md"),
    Chunk(text="Unrelated shipping note.", source="faq.md"),
]


class TestVectorIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "index")
        from src.vectorstore import VectorIndex

        self.VectorIndex = VectorIndex
        self.embedder = FakeEmbedder()

    def tearDown(self):
        self.tmp.cleanup()

    def make(self):
        return self.VectorIndex(self.dir, "gpt-4o-mini", "", embedder=self.embedder)

    def test_search_ranks_by_similarity_and_keeps_metadata(self):
        index = self.make()
        index.rebuild(CHUNKS, "fp")
        results = index.search("what are your hours?", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].text, "Opening hours are 9am to 6pm.")
        self.assertEqual(results[0].source, "faq.md")
        self.assertIsNone(results[0].page)
        pdf = index.search("returns policy", top_k=1)[0]
        self.assertEqual((pdf.source, pdf.page), ("guide.pdf", 3))

    def test_top_k_caps_results(self):
        index = self.make()
        index.rebuild(CHUNKS, "fp")
        self.assertEqual(len(index.search("hours", top_k=10)), 3)
        self.assertEqual(index.search("hours", top_k=0), [])

    def test_empty_index_returns_nothing(self):
        self.assertEqual(self.make().search("hours", top_k=3), [])

    def test_fingerprint_includes_embedding_identity(self):
        index = self.make()
        self.assertIsNone(index.current_fingerprint())
        index.rebuild(CHUNKS, "abc123")
        self.assertEqual(index.current_fingerprint(), "fake:1:abc123")
        self.assertEqual(index.expected_fingerprint("abc123"), "fake:1:abc123")

    def test_saved_index_is_reused_after_restart(self):
        self.make().rebuild(CHUNKS, "fp")
        reopened = self.make()
        self.assertEqual(reopened.current_fingerprint(), reopened.expected_fingerprint("fp"))
        self.assertEqual(reopened.search("hours", top_k=1)[0].text, "Opening hours are 9am to 6pm.")
        self.assertEqual(self.embedder.doc_calls, 1)  # not re-embedded

    def test_changed_identity_invalidates_the_index(self):
        self.make().rebuild(CHUNKS, "fp")
        other = FakeEmbedder()
        other.identity = "fake:2"
        index = self.VectorIndex(self.dir, "gpt-4o-mini", "", embedder=other)
        self.assertNotEqual(index.current_fingerprint(), index.expected_fingerprint("fp"))

    def test_damaged_file_means_no_index(self):
        os.makedirs(self.dir)
        for bad in ("{not json", json.dumps({"items": []}), json.dumps({"fingerprint": 3, "items": []})):
            with open(os.path.join(self.dir, "index.json"), "w") as f:
                f.write(bad)
            index = self.make()
            self.assertIsNone(index.current_fingerprint())
            self.assertEqual(index.search("hours", top_k=3), [])

    def test_wrong_vector_count_is_rejected_and_keeps_old_index(self):
        index = self.make()
        index.rebuild(CHUNKS, "fp")
        self.embedder.embed_documents = lambda texts: [[1.0, 0.0]]
        with self.assertRaises(ValueError):
            index.rebuild(CHUNKS, "fp2")
        self.assertEqual(index.current_fingerprint(), "fake:1:fp")

    def test_openai_default_embedder_names_its_model(self):
        mod = ModuleType("langchain_openai")
        mod.OpenAIEmbeddings = FakeOpenAIEmbeddings
        with mock.patch.dict(sys.modules, {"langchain_openai": mod}):
            index = self.VectorIndex(self.dir, "gpt-4o-mini", "sk-x")
        self.assertEqual(index.expected_fingerprint("abc"), "text-embedding-3-small:abc")


class TestAvailability(unittest.TestCase):
    def test_gemini_needs_nothing_extra(self):
        from src.vectorstore import vector_search_available

        self.assertTrue(vector_search_available("gemini"))

    def test_openai_needs_the_langchain_package(self):
        from src.vectorstore import vector_search_available

        with mock.patch.dict(sys.modules, {"langchain_openai": None}):
            self.assertFalse(vector_search_available("openai"))
        mod = ModuleType("langchain_openai")
        mod.OpenAIEmbeddings = FakeOpenAIEmbeddings
        with mock.patch.dict(sys.modules, {"langchain_openai": mod}):
            self.assertTrue(vector_search_available("openai"))


if __name__ == "__main__":
    unittest.main()
