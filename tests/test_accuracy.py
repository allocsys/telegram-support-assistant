"""Accuracy question set, keyword path only (no key, no network).

KEYWORD_FLOOR is a regression floor, set just under the measured keyword-only
score (71% on this deliberately paraphrased set). It is not the 90% target:
that one is for the LLM + vector path and is measured with
`python scripts/accuracy.py` when API keys are available.
"""
import os
import unittest

from src.corpus import load_documents, split_chunks
from src.evaluate import Report, format_report, load_cases, run
from src.retrieval import search_chunks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, "tests", "accuracy_cases.json")
KEYWORD_FLOOR = 0.70


def keyword_ask(chunks):
    def ask(question):
        hits = search_chunks(chunks, question)
        return [h.chunk.text for h in hits], not hits

    return ask


class TestAccuracySet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases(CASES)
        cls.chunks = split_chunks(load_documents(os.path.join(ROOT, "demo")))

    def test_every_expected_phrase_exists_in_the_demo_documents(self):
        text = " ".join(c.text for c in self.chunks).lower()
        for case in self.cases:
            if case["expect"] is not None:
                self.assertIn(case["expect"].lower(), text, case["question"])

    def test_set_has_both_kinds_of_question(self):
        self.assertGreaterEqual(sum(c["expect"] is not None for c in self.cases), 30)
        self.assertGreaterEqual(sum(c["expect"] is None for c in self.cases), 8)

    def test_keyword_path_stays_above_its_floor(self):
        report = run(self.cases, keyword_ask(self.chunks))
        self.assertGreaterEqual(report.accuracy, KEYWORD_FLOOR, format_report(report, "keyword"))

    def test_literal_questions_are_found(self):
        # The demo headings themselves must always retrieve their own section.
        literal = [
            {"question": "What are your opening hours?", "expect": "Saturday from 10am to 2pm"},
            {"question": "What is your return policy?", "expect": "within 14 days of purchase"},
            {"question": "What warranty do products have?", "expect": "12-month warranty"},
        ]
        self.assertEqual(run(literal, keyword_ask(self.chunks)).accuracy, 1.0)


class TestScoring(unittest.TestCase):
    def test_scoring_rules(self):
        cases = [
            {"question": "a", "expect": "alpha"},
            {"question": "b", "expect": "beta"},
            {"question": "c", "expect": "gamma"},
            {"question": "d", "expect": None},
            {"question": "e", "expect": None},
        ]
        answers = {
            "a": (["has ALPHA in it"], False),  # right excerpt, any case
            "b": (["nothing useful"], False),  # wrong excerpt
            "c": (["gamma"], True),  # refused an answerable question
            "d": ([], True),  # correctly refused
            "e": (["something"], False),  # answered an unanswerable question
        }
        report = run(cases, lambda q: answers[q])
        self.assertEqual([r.passed for r in report.results], [True, False, False, True, False])
        self.assertAlmostEqual(report.accuracy, 0.4)
        self.assertAlmostEqual(report.in_scope, 1 / 3)
        self.assertAlmostEqual(report.out_of_scope, 0.5)
        self.assertEqual(len(report.failures), 3)

    def test_empty_report_is_perfect_and_formats(self):
        self.assertEqual(Report().accuracy, 1.0)
        self.assertIn("0/0", format_report(Report()))

    def test_bad_case_files_are_rejected(self):
        import json
        import tempfile

        for bad in ([{"expect": "x"}], [{"question": "  ", "expect": None}], [{"question": "q", "expect": 5}]):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(bad, f)
            self.addCleanup(os.unlink, f.name)
            with self.assertRaises(ValueError):
                load_cases(f.name)


if __name__ == "__main__":
    unittest.main()
