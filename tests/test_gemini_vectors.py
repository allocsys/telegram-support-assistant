"""Gemini vector search: provider choice, the Gemini client, config, and index wiring.

No network needed: the HTTP call is a fake.
"""
import json
import math
import os
import sys
import tempfile
import unittest
from types import ModuleType
from unittest import mock

from src.config import load_config
from src.corpus import Chunk
from src.embeddings import (
    GEMINI_BATCH,
    GEMINI_DIMENSIONS,
    EmbeddingError,
    GeminiEmbedder,
    resolve_provider,
)


def fake_http(*replies):
    """Scripted (status, payload) replies for batchEmbedContents; the last one repeats."""
    calls = []
    replies = list(replies)

    def post(url, headers, body, timeout):
        calls.append({"url": url, "key": headers["x-goog-api-key"], "body": json.loads(body)})
        status, payload = replies[0] if len(replies) == 1 else replies.pop(0)
        return status, json.dumps(payload)

    post.calls = calls
    return post


def ok_for(n, values=(3.0, 4.0)):
    """A successful reply with n identical embeddings."""
    return (200, {"embeddings": [{"values": list(values)} for _ in range(n)]})


class TestResolveProvider(unittest.TestCase):
    def test_auto_prefers_openai_then_gemini_then_none(self):
        self.assertEqual(resolve_provider("auto", True, True), "openai")
        self.assertEqual(resolve_provider("auto", False, True), "gemini")
        self.assertIsNone(resolve_provider("auto", False, False))

    def test_explicit_choices(self):
        self.assertEqual(resolve_provider("gemini", True, True), "gemini")
        self.assertIsNone(resolve_provider("gemini", True, False))
        self.assertEqual(resolve_provider("openai", True, True), "openai")
        self.assertIsNone(resolve_provider("openai", False, True))
        self.assertIsNone(resolve_provider("off", True, True))

    def test_empty_setting_means_auto(self):
        self.assertEqual(resolve_provider("", False, True), "gemini")


class TestGeminiEmbedder(unittest.TestCase):
    def test_documents_are_batched_and_unit_length(self):
        http = fake_http(ok_for(100), ok_for(100), ok_for(50))
        embedder = GeminiEmbedder(["k1"], http_post=http)
        vectors = embedder.embed_documents(["x"] * 250)
        self.assertEqual(len(vectors), 250)
        self.assertEqual(len(http.calls), 3)
        self.assertEqual(len(http.calls[0]["body"]["requests"]), GEMINI_BATCH)
        norm = math.sqrt(sum(v * v for v in vectors[0]))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_request_shape_and_task_types(self):
        http = fake_http(ok_for(1))
        GeminiEmbedder(["k1"], http_post=http).embed_query("What are your hours?")
        call = http.calls[0]
        self.assertTrue(call["url"].endswith("/models/gemini-embedding-001:batchEmbedContents"))
        self.assertEqual(call["key"], "k1")
        req = call["body"]["requests"][0]
        self.assertEqual(req["model"], "models/gemini-embedding-001")
        self.assertEqual(req["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(req["outputDimensionality"], GEMINI_DIMENSIONS)
        self.assertEqual(req["content"]["parts"][0]["text"], "What are your hours?")

    def test_documents_use_the_document_task_type(self):
        http = fake_http(ok_for(2))
        GeminiEmbedder(["k1"], http_post=http).embed_documents(["a", "b"])
        self.assertEqual(
            {r["taskType"] for r in http.calls[0]["body"]["requests"]}, {"RETRIEVAL_DOCUMENT"}
        )

    def test_rate_limited_key_hands_over_to_the_next(self):
        http = fake_http((429, {"error": {"message": "quota"}}), ok_for(1))
        vectors = GeminiEmbedder(["k1", "k2"], http_post=http).embed_query("hi")
        self.assertEqual([round(v, 1) for v in vectors], [0.6, 0.8])
        self.assertEqual([c["key"] for c in http.calls], ["k1", "k2"])

    def test_every_key_failing_raises(self):
        http = fake_http((503, {"error": {"message": "overloaded"}}))
        with self.assertRaisesRegex(EmbeddingError, "every key"):
            GeminiEmbedder(["k1", "k2"], http_post=http).embed_query("hi")

    def test_wrong_number_of_embeddings_raises(self):
        http = fake_http(ok_for(1))
        with self.assertRaisesRegex(EmbeddingError, "expected 2"):
            GeminiEmbedder(["k1"], http_post=http).embed_documents(["a", "b"])

    def test_network_error_is_an_embedding_error_after_all_keys(self):
        def broken(url, headers, body, timeout):
            raise OSError("no route")

        with self.assertRaises(EmbeddingError):
            GeminiEmbedder(["k1"], http_post=broken).embed_query("hi")

    def test_no_keys_is_rejected_up_front(self):
        with self.assertRaises(EmbeddingError):
            GeminiEmbedder([])

    def test_identity_names_model_and_dimensions(self):
        self.assertEqual(GeminiEmbedder(["k1"]).identity, "gemini:gemini-embedding-001:768")


class TestEmbeddingProviderConfig(unittest.TestCase):
    def test_default_is_auto(self):
        self.assertEqual(load_config({"BOT_TOKEN": "tok"}).embedding_provider, "auto")

    def test_explicit_values_are_accepted(self):
        for value in ("openai", "gemini", "off", "AUTO"):
            cfg = load_config({"BOT_TOKEN": "tok", "EMBEDDING_PROVIDER": value})
            self.assertEqual(cfg.embedding_provider, value.lower())

    def test_unknown_value_names_the_setting(self):
        with self.assertRaisesRegex(ValueError, "EMBEDDING_PROVIDER"):
            load_config({"BOT_TOKEN": "tok", "EMBEDDING_PROVIDER": "cohere"})


# --- index wiring -----------------------------------------------------------

def fake_modules():
    openai_mod = ModuleType("langchain_openai")
    openai_mod.OpenAIEmbeddings = lambda model, api_key: mock.Mock()
    return {"langchain_openai": openai_mod}


class TestGeminiVectorIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._patch = mock.patch.dict(sys.modules, fake_modules())
        self._patch.start()
        from src.vectorstore import VectorIndex, vector_search_available

        self.VectorIndex = VectorIndex
        self.assertTrue(vector_search_available("gemini"))

    def tearDown(self):
        self._patch.stop()
        self.tmp.cleanup()

    def test_gemini_index_fingerprint_names_the_gemini_identity(self):
        embedder = GeminiEmbedder(["k1"], http_post=fake_http(ok_for(1)))
        index = self.VectorIndex(self.tmp.name, "gpt-4o-mini", "", embedder=embedder)
        index.rebuild([Chunk(text="Returns in 14 days.", source="faq.md")], "abc")
        self.assertEqual(index.current_fingerprint(), "gemini:gemini-embedding-001:768:abc")
        self.assertEqual(index.expected_fingerprint("abc"), "gemini:gemini-embedding-001:768:abc")

    def test_switching_provider_changes_the_fingerprint(self):
        gemini = GeminiEmbedder(["k1"], http_post=fake_http(ok_for(1)))
        index = self.VectorIndex(self.tmp.name, "gpt-4o-mini", "", embedder=gemini)
        index.rebuild([Chunk(text="x", source="faq.md")], "abc")
        openai_index = self.VectorIndex(self.tmp.name, "gpt-4o-mini", "sk-x")
        self.assertNotEqual(openai_index.expected_fingerprint("abc"), index.current_fingerprint())


class TestDocsRagUsesGeminiVectors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmp.name, "faq.md"), "w", encoding="utf-8") as f:
            f.write("## What are your opening hours?\nWe are open from 9am to 6pm.\n")

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **extra):
        env = {
            "BOT_TOKEN": "tok",
            "DOCS_DIR": self.tmp.name,
            "GEMINI_API_KEYS": "k1",
            "CHROMA_DIR": os.path.join(self.tmp.name, "chroma"),
            "QUESTIONS_LOG": os.path.join(self.tmp.name, "q.log"),
            "UNANSWERED_LOG": os.path.join(self.tmp.name, "u.log"),
        }
        env.update(extra)
        return load_config(env)

    def test_gemini_only_config_builds_a_gemini_index(self):
        from src import rag

        built = {}

        class FakeIndex:
            def __init__(self, chroma_dir, model, api_key, embedder=None):
                built["embedder"] = embedder

            def current_fingerprint(self):
                return None

            def expected_fingerprint(self, fp):
                return f"x:{fp}"

            def rebuild(self, chunks, fp):
                built["chunks"] = len(chunks)

            def search(self, question, top_k):
                return [Chunk(text="We are open from 9am to 6pm.", source="faq.md")]

        with mock.patch.object(rag, "VectorIndex", FakeIndex), \
                mock.patch.object(rag, "vector_search_available", return_value=True):
            bot = rag.FAQBot(self.config())
        self.assertIsInstance(built["embedder"], GeminiEmbedder)
        self.assertEqual(built["chunks"], 1)
        self.assertIsNotNone(bot.vector)

    def test_provider_off_keeps_keyword_search(self):
        from src import rag

        with mock.patch.object(rag, "VectorIndex") as index_cls:
            bot = rag.FAQBot(self.config(EMBEDDING_PROVIDER="off"))
        index_cls.assert_not_called()
        self.assertIsNone(bot.vector)

    def test_vector_error_falls_back_to_keyword_retrieval(self):
        from src import rag

        class BrokenIndex:
            def __init__(self, *args, **kwargs):
                pass

            def current_fingerprint(self):
                return None

            def expected_fingerprint(self, fp):
                return fp

            def rebuild(self, chunks, fp):
                raise EmbeddingError("Gemini embedding failed for every key")

        with mock.patch.object(rag, "VectorIndex", BrokenIndex), \
                mock.patch.object(rag, "vector_search_available", return_value=True):
            bot = rag.FAQBot(self.config())
        self.assertIsNone(bot.vector)
        bot.cascade_chat = None  # extractive: no network in this test
        ans = bot.answer("when are you open?")
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("9am to 6pm", ans.text)


if __name__ == "__main__":
    unittest.main()
