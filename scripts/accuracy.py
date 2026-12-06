"""Run the accuracy question set against the real bot pipeline.

    DOCS_DIR=demo python scripts/accuracy.py [--target 0.9] [--cases tests/accuracy_cases.json]

Uses whatever the environment configures (OPENAI_API_KEY / GEMINI_API_KEYS and
embeddings), so with keys it measures the full LLM + vector path; without
keys it measures the keyword path. Logs and the index go to a temp folder.
Exit code 1 when accuracy is below --target. Questions run one after another,
so a free-tier key is not hit in parallel.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config  # noqa: E402
from src.evaluate import format_report, load_cases, run  # noqa: E402
from src.rag import FAQBot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=float, default=0.9)
    parser.add_argument("--cases", default="tests/accuracy_cases.json")
    args = parser.parse_args()

    tmp = tempfile.mkdtemp(prefix="accuracy-")
    env = dict(os.environ)
    env.setdefault("BOT_TOKEN", "accuracy-run")
    env.setdefault("DOCS_DIR", "demo")
    env["QUESTIONS_LOG"] = os.path.join(tmp, "questions.log")
    env["UNANSWERED_LOG"] = os.path.join(tmp, "unanswered.log")
    env["FEEDBACK_LOG"] = os.path.join(tmp, "feedback.log")
    env["ESCALATION_LOG"] = os.path.join(tmp, "escalations.log")
    env["CHROMA_DIR"] = os.path.join(tmp, "chroma")
    env["SEMANTIC_CACHE"] = "off"
    bot = FAQBot(load_config(env))

    def ask(question: str):
        answer = bot.answer(question)
        return [h.chunk.text for h in answer.hits], answer.mode == "fallback"

    report = run(load_cases(args.cases), ask)
    mode = "LLM" if bot._llm_configured() else "keyword, no LLM"
    print(format_report(report, mode))
    if report.accuracy < args.target:
        print(f"Below the target of {args.target:.0%}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
