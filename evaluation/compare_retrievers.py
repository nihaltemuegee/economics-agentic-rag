"""Compare retrieval backends on a small set of questions with known-relevant sources.

Run with:
    python evaluation/compare_retrievers.py

Calls the graph's actual retrieval path (src/rag/retrieval_router.py)
directly for each backend, in-process — no HTTP server needed, and no
pandas: just plain Python and a small hand-formatted text table.

Chroma and Pinecone are evaluated "if available" — if every single question
comes back as that backend's error shape (see retrieval_router.py's module
docstring), the whole backend is skipped from the table rather than shown
as an all-zero row. Both need OPENAI_API_KEY configured and their index
actually built first (scripts/build_chroma_index.py /
scripts/build_pinecone_index.py); Pinecone additionally needs
PINECONE_API_KEY.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# So `python evaluation/compare_retrievers.py` finds `src` regardless of the
# current working directory it's launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.config import get_settings  # noqa: E402
from src.rag.retrieval_router import retrieve_documents  # noqa: E402

RETRIEVAL_EVAL_QUESTIONS_PATH = (
    Path(__file__).resolve().parent.parent / "evaluation" / "retrieval_eval_questions.json"
)
TOP_K = 5
BACKENDS = ["keyword", "chroma", "pinecone"]


def load_retrieval_eval_questions(path: Path = RETRIEVAL_EVAL_QUESTIONS_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _retrieve_with_backend(backend: str, query: str, top_k: int = TOP_K) -> list[dict]:
    """Call retrieve_documents() with VECTOR_BACKEND temporarily forced to `backend`,
    regardless of what's actually configured in .env — restores the original value
    (and the settings cache) afterward, so this has no lasting effect on the process."""
    original = os.environ.get("VECTOR_BACKEND")
    os.environ["VECTOR_BACKEND"] = backend
    get_settings.cache_clear()
    try:
        return retrieve_documents(query, top_k=top_k)
    finally:
        if original is None:
            os.environ.pop("VECTOR_BACKEND", None)
        else:
            os.environ["VECTOR_BACKEND"] = original
        get_settings.cache_clear()


def _is_backend_error(results: list[dict]) -> bool:
    """True if `results` is the single-item "backend failed" shape retrieve_documents()
    produces on any error (missing key, unimplemented backend, network failure, ...)."""
    return len(results) == 1 and str(results[0]["source"]).endswith("_error")


def _score_question(results: list[dict], relevant_sources: list[str]) -> dict[str, Any]:
    sources = [r["source"] for r in results]
    return {
        "top_1_match": bool(sources) and sources[0] in relevant_sources,
        "top_3_match": any(source in relevant_sources for source in sources[:3]),
        "relevant_count": sum(1 for source in sources if source in relevant_sources),
    }


def evaluate_backend(backend: str, questions: list[dict[str, Any]], top_k: int = TOP_K) -> dict | None:
    """Run every question through `backend` and average the metrics.

    Returns None if the backend isn't available at all — every question
    came back as that backend's error shape — so callers can skip it
    rather than show a meaningless all-zero row. A backend that fails on
    only *some* questions (a transient error) still gets scored on the
    rest; those individual questions are excluded from its average rather
    than counted as a zero, since they represent "couldn't retrieve" more
    than "retrieved the wrong thing."
    """
    per_question = []
    error_count = 0

    for example in questions:
        results = _retrieve_with_backend(backend, example["question"], top_k)
        if _is_backend_error(results):
            error_count += 1
            continue
        per_question.append(_score_question(results, example["relevant_sources"]))

    if error_count == len(questions):
        return None

    total = len(per_question)
    return {
        "backend": backend,
        "questions_evaluated": total,
        "top_1_source_match": sum(q["top_1_match"] for q in per_question) / total,
        "top_3_source_match": sum(q["top_3_match"] for q in per_question) / total,
        "avg_relevant_results": sum(q["relevant_count"] for q in per_question) / total,
    }


def run_comparison(questions: list[dict[str, Any]], top_k: int = TOP_K) -> tuple[list[dict], list[str]]:
    """Evaluate every backend in BACKENDS. Returns (summaries, skipped_backend_names)."""
    summaries = []
    skipped = []

    for backend in BACKENDS:
        summary = evaluate_backend(backend, questions, top_k)
        if summary is None:
            skipped.append(backend)
        else:
            summaries.append(summary)

    return summaries, skipped


def print_comparison_table(summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        print("No retrieval backends were available to compare.")
        return

    headers = ["Backend", "Top-1 Match", "Top-3 Match", "Avg Relevant Results"]
    rows = [
        [
            summary["backend"],
            f"{summary['top_1_source_match'] * 100:.1f}%",
            f"{summary['top_3_source_match'] * 100:.1f}%",
            f"{summary['avg_relevant_results']:.2f}",
        ]
        for summary in summaries
    ]

    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def format_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(width) for cell, width in zip(cells, widths))

    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))


if __name__ == "__main__":
    questions = load_retrieval_eval_questions()
    summaries, skipped = run_comparison(questions)

    print(f"Retrieval backend comparison ({len(questions)} questions, top_k={TOP_K})\n")
    print_comparison_table(summaries)

    if skipped:
        print(f"\nSkipped (not available): {', '.join(skipped)}")
