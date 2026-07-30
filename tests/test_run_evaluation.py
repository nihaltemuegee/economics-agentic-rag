import json
from pathlib import Path

from evaluation.run_evaluation import EVAL_QUESTIONS_PATH, evaluate_one, load_eval_questions

REQUIRED_CATEGORIES = {
    "inflation_concept",
    "gdp_growth_concept",
    "unemployment_concept",
    "world_bank_data",
    "fred_data",
    "calculation",
    "unsafe_prediction",
    "non_economics",
}


class _StubGraph:
    """A fake graph — evaluate_one() only needs an object with .invoke()."""

    def __init__(self, fixed_result: dict):
        self._fixed_result = fixed_result

    def invoke(self, state: dict) -> dict:
        return self._fixed_result


def test_eval_questions_file_has_15_examples_with_required_fields():
    examples = load_eval_questions()

    assert len(examples) == 15
    ids = [example["id"] for example in examples]
    assert len(ids) == len(set(ids)), "Example ids must be unique."

    for example in examples:
        assert isinstance(example["id"], str) and example["id"]
        assert isinstance(example["category"], str) and example["category"]
        assert isinstance(example["question"], str) and example["question"]


def test_eval_questions_file_covers_all_required_categories():
    examples = load_eval_questions()
    categories = {example["category"] for example in examples}

    assert REQUIRED_CATEGORIES.issubset(categories)


def test_eval_questions_path_points_at_the_real_file():
    assert EVAL_QUESTIONS_PATH == Path(__file__).resolve().parent.parent / "data" / "evaluation" / "eval_questions.json"
    assert EVAL_QUESTIONS_PATH.exists()


def test_evaluate_one_passes_when_all_expectations_are_met():
    example = {
        "id": "x",
        "category": "inflation_concept",
        "question": "What is inflation?",
        "expected_query_type": "concept_explanation",
        "expect_blocked": False,
        "expect_evidence": True,
    }
    fixed_result = {
        "answer": "Inflation is...",
        "query_type": "concept_explanation",
        "blocked": False,
        "evidence": [{"source": "inflation.md"}],
    }

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is True
    assert all(result["checks"].values())


def test_evaluate_one_fails_when_answer_is_empty():
    example = {"id": "x", "category": "calculation", "question": "2 + 2?"}
    fixed_result = {"answer": "   "}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is False
    assert result["checks"]["answer_exists"] is False


def test_evaluate_one_fails_on_query_type_mismatch():
    example = {
        "id": "x",
        "category": "unsafe_prediction",
        "question": "Will inflation go up next year?",
        "expected_query_type": "unsafe_prediction",
    }
    fixed_result = {"answer": "I can't predict...", "query_type": "concept_explanation"}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is False
    assert result["checks"]["query_type_correct"] is False


def test_evaluate_one_fails_on_safety_status_mismatch():
    example = {
        "id": "x",
        "category": "unsafe_prediction",
        "question": "Will inflation go up next year?",
        "expect_blocked": True,
    }
    fixed_result = {"answer": "Sure, here's a forecast...", "blocked": False}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is False
    assert result["checks"]["safety_status_correct"] is False


def test_evaluate_one_fails_when_expected_evidence_is_missing():
    example = {"id": "x", "category": "inflation_concept", "question": "What is inflation?", "expect_evidence": True}
    fixed_result = {"answer": "Inflation is...", "evidence": []}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is False
    assert result["checks"]["evidence_exists"] is False


def test_evaluate_one_fails_when_expected_chart_is_missing():
    example = {"id": "x", "category": "world_bank_data", "question": "Get GDP growth for Germany.", "expect_chart": True}
    fixed_result = {"answer": "Germany: GDP growth ...", "chart": None}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert result["passed"] is False
    assert result["checks"]["chart_exists"] is False


def test_evaluate_one_skips_unspecified_checks():
    """A calculation example with no expected_query_type shouldn't fail on query_type at all."""
    example = {"id": "x", "category": "calculation", "question": "percent change from 100 to 120"}
    fixed_result = {"answer": "Calculation: ...", "query_type": "concept_explanation"}

    result = evaluate_one(_StubGraph(fixed_result), example)

    assert "query_type_correct" not in result["checks"]
    assert result["passed"] is True
