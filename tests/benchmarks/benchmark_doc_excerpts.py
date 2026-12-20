#!/usr/bin/env python3
"""
Which docs reach Gemini and Codex with a question (#180), offline and free.

Both get an excerpt of every project doc on every turn, since they cannot open a file.
LLM_LIGHT_DOC_EXCERPTS=<n> sends the n closest to the question instead. For several n, this
reports how often the doc that answers is among them, with llm_light's own skeleton and
ranking, and the tokens of skeleton plus excerpts (estimated at 4 characters each).

    python tests/benchmarks/benchmark_doc_excerpts.py

An excerpt that is sent is the one sent today, so a doc question whose doc is among them
loses only the other docs' excerpts. What that does to answers needs the live
benchmark_answer_quality.py --experiment docs-ranked.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from llm_light import config, providers, skeleton, state  # noqa: E402
from llm_light.retrieval import _estimate_tokens  # noqa: E402

FIXTURES = ("doc_questions", "doc_questions_heldout", "repo_questions")
LIMITS = (4, 6, 8, 10, 12)


def _header(path: str) -> str:
    return f"<!-- {Path(path)} -->"   # how _render_md_file opens an excerpt


def measure(questions, limit) -> tuple:
    """(questions whose doc was sent, questions that have one, mean tokens sent)."""
    config.DOC_EXCERPTS = limit
    prefix = skeleton.build_skeleton()
    found = asked = tokens = 0
    for q in questions:
        docs = skeleton.doc_excerpts(q["question"])
        tokens += _estimate_tokens(prefix) + _estimate_tokens(docs)
        if q["kind"] == "doc":
            asked += 1
            found += _header(q["file"]) in prefix + docs
    return found, asked, tokens / len(questions)


def main() -> int:
    state.provider = providers.get("codex")
    for name in FIXTURES:
        questions = json.loads((ROOT / "tests" / "fixtures" / f"{name}.json").read_text(encoding="utf-8"))["questions"]
        questions = [q for q in questions if q["kind"] != "unrelated"]
        print(f"{name}, {len(questions)} questions")
        for limit in (0, *LIMITS):
            found, asked, tokens = measure(questions, limit)
            label = f"closest {limit}" if limit else "every excerpt"
            doc = f"doc sent {found:2}/{asked}" if asked else "code questions"
            print(f"  {label:14} {doc:15} skeleton and excerpts {tokens:,.0f} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
