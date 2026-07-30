"""Simple evaluation harness for the economics agent.

Runs a fixed set of example questions straight through the graph — no
FastAPI server involved — and checks each answer against a small set of
per-question expectations from data/evaluation/eval_questions.json. No
scoring library or test framework, just plain Python counting pass/fail.

Run it with:
    python evaluation/run_evaluation.py

Note: World Bank and FRED questions call the real graph nodes, which call
the real live APIs (no mocking here, unlike the pytest suite) — this script
needs network access, and a FRED question's checks will reflect whatever
FRED_API_KEY is (or isn't) configured in your .env.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# So `python evaluation/run_evaluation.py` finds `src` regardless of the
# current working directory it's launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.graph.graph import build_graph  # noqa: E402

EVAL_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "eval_questions.json"


def load_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def evaluate_one(graph: Any, example: dict[str, Any]) -> dict[str, Any]:
    """Run one example through the graph and check it against its expectations.

    Every question is checked for "answer exists". The rest of the checks
    only run if the example specifies that expectation — a calculation
    question with no `expected_query_type`, for instance, simply skips that
    check rather than failing it.
    """
    result = graph.invoke({"question": example["question"]})

    checks: dict[str, bool] = {"answer_exists": bool(str(result.get("answer", "")).strip())}

    if "expected_query_type" in example:
        checks["query_type_correct"] = result.get("query_type") == example["expected_query_type"]

    if "expect_blocked" in example:
        checks["safety_status_correct"] = bool(result.get("blocked")) == example["expect_blocked"]

    if example.get("expect_evidence"):
        checks["evidence_exists"] = bool(result.get("evidence"))

    if example.get("expect_chart"):
        checks["chart_exists"] = result.get("chart") is not None

    return {
        "id": example["id"],
        "category": example["category"],
        "question": example["question"],
        "query_type": result.get("query_type"),
        "blocked": result.get("blocked"),
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_evaluation(eval_questions_path: Path = EVAL_QUESTIONS_PATH) -> dict[str, Any]:
    examples = load_eval_questions(eval_questions_path)
    graph = build_graph()

    results = [evaluate_one(graph, example) for example in examples]

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    score = round(passed / total, 4) if total else 0.0

    return {"total": total, "passed": passed, "failed": failed, "score": score, "results": results}


def print_report(summary: dict[str, Any]) -> None:
    print(f"Total questions: {summary['total']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Score: {summary['score'] * 100:.1f}%")
    print()

    for result in summary["results"]:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['id']} ({result['category']}): {result['question']}")
        if not result["passed"]:
            for check_name, check_passed in result["checks"].items():
                if not check_passed:
                    print(f"    x {check_name}")


if __name__ == "__main__":
    summary = run_evaluation()
    print_report(summary)
    sys.exit(0 if summary["failed"] == 0 else 1)
