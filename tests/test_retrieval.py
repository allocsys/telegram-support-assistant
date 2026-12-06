import unittest

from src.corpus import Chunk
from src.retrieval import search_chunks, tokenize


class TestTokenize(unittest.TestCase):
    def test_english_stopwords_and_punctuation(self):
        self.assertEqual(tokenize("What are YOUR opening hours?"), ["opening", "hours"])
        self.assertEqual(tokenize("How do I book a table?!"), ["book", "table"])

    def test_keeps_non_english_words(self):
        self.assertEqual(tokenize("ساعات کاری شما چیست؟"), ["ساعات", "کاری", "شما"])
        self.assertEqual(tokenize("ما هي ساعات العمل؟"), ["ساعات", "العمل"])

    def test_single_latin_letter_dropped(self):
        self.assertEqual(tokenize("what is C?"), [])


class TestSearch(unittest.TestCase):
    CHUNKS = [
        Chunk(text="We are open from 9am to 6pm, Monday to Friday.", source="faq.md"),
        Chunk(text="Book a table by sending /book in this chat.", source="faq.md"),
        Chunk(text="Returns are accepted within 14 days with a receipt.", source="faq.md"),
    ]

    def test_ranks_relevant_chunk_first(self):
        hits = search_chunks(self.CHUNKS, "when are you open?")
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("9am", hits[0].chunk.text)

    def test_no_match_returns_empty(self):
        self.assertEqual(search_chunks(self.CHUNKS, "quantum chromodynamics Lagrangian"), [])

    def test_duplicate_question_tokens_do_not_inflate_score(self):
        # "hours hours hours cats" against a chunk that mentions "hours"
        # but not "cats": without dedupe the score would be 3/4 = 0.75;
        # with dedupe it is 1/2 = 0.5.
        chunks = [Chunk(text="Our opening hours are 9am to 6pm.", source="faq.md")]
        hits = search_chunks(chunks, "hours hours hours cats", min_score=0.0)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].score, 0.5)

    def test_top_k_limits(self):
        hits = search_chunks(self.CHUNKS, "how do I book", top_k=1)
        self.assertEqual(len(hits), 1)

    def test_persian_question_matches_persian_chunk(self):
        chunks = [Chunk(text="ساعات کاری ما از ۹ صبح تا ۶ عصر است.", source="faq.md")]
        hits = search_chunks(chunks, "ساعات کاری؟")
        self.assertEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
