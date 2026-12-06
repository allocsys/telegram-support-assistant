"""Accuracy scoring for the question set in tests/accuracy_cases.json.

A case is {"question": ..., "expect": "<phrase from the right answer>"}, or
"expect": null for a question the documents cannot answer. An in-scope
question passes when the bot did not refuse and one of the excerpts it used
contains the expected phrase. An out-of-scope question passes when the bot
refused ("I'm not sure"). Stdlib only, so it runs without any API key.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Result:
    question: str
    expect: str | None
    passed: bool
    detail: str = ""


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)

    def _rate(self, rows: list[Result]) -> float:
        return sum(r.passed for r in rows) / len(rows) if rows else 1.0

    @property
    def accuracy(self) -> float:
        return self._rate(self.results)

    @property
    def in_scope(self) -> float:
        return self._rate([r for r in self.results if r.expect is not None])

    @property
    def out_of_scope(self) -> float:
        return self._rate([r for r in self.results if r.expect is None])

    @property
    def failures(self) -> list[Result]:
        return [r for r in self.results if not r.passed]


def load_cases(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    for case in cases:
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError(f"case without a question: {case!r}")
        if case.get("expect") is not None and not isinstance(case["expect"], str):
            raise ValueError(f"expect must be a string or null: {case!r}")
    return cases


def run(cases: list[dict], ask: Callable[[str], tuple[list[str], bool]]) -> Report:
    """Score every case. ask(question) returns (excerpt texts used, refused)."""
    report = Report()
    for case in cases:
        question, expect = case["question"], case.get("expect")
        texts, refused = ask(question)
        if expect is None:
            passed = refused
            detail = "" if passed else "answered a question the documents do not cover"
        elif refused:
            passed, detail = False, "refused"
        else:
            passed = any(expect.lower() in t.lower() for t in texts)
            detail = "" if passed else "right excerpt not used"
        report.results.append(Result(question, expect, passed, detail))
    return report


def format_report(report: Report, label: str = "") -> str:
    total = len(report.results)
    passed = sum(r.passed for r in report.results)
    lines = [
        f"Accuracy{f' ({label})' if label else ''}: {passed}/{total} = {report.accuracy:.0%}",
        f"  in the documents: {report.in_scope:.0%}   not in the documents (must refuse): {report.out_of_scope:.0%}",
    ]
    for r in report.failures:
        lines.append(f"  FAIL [{r.detail}] {r.question}")
    return "\n".join(lines)
