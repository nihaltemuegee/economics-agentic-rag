from unittest.mock import patch

from evaluation.compare_retrievers import (
    RETRIEVAL_EVAL_QUESTIONS_PATH,
    _is_backend_error,
    _score_question,
    evaluate_backend,
    load_retrieval_eval_questions,
    print_comparison_table,
    run_comparison,
)


def test_retrieval_eval_questions_file_has_10_examples_with_required_fields():
    questions = load_retrieval_eval_questions()

    assert len(questions) == 10
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "Question ids must be unique."

    for question in questions:
        assert isinstance(question["id"], str) and question["id"]
        assert isinstance(question["question"], str) and question["question"]
        assert isinstance(question["relevant_sources"], list) and question["relevant_sources"]
        assert all(isinstance(source, str) and source.endswith(".md") for source in question["relevant_sources"])


def test_retrieval_eval_questions_path_points_at_the_real_file():
    assert RETRIEVAL_EVAL_QUESTIONS_PATH.exists()


def test_is_backend_error_detects_the_error_shape():
    error_result = [{"source": "pinecone_error", "chunk": 0, "preview": "boom", "score": None}]
    assert _is_backend_error(error_result) is True


def test_is_backend_error_false_for_real_results():
    real_results = [{"source": "inflation.md", "chunk": 0, "preview": "...", "score": None}]
    assert _is_backend_error(real_results) is False


def test_is_backend_error_false_for_empty_list():
    assert _is_backend_error([]) is False


def test_score_question_top_1_and_top_3_match():
    results = [
        {"source": "inflation.md", "chunk": 0, "preview": "...", "score": None},
        {"source": "unemployment.md", "chunk": 0, "preview": "...", "score": None},
    ]

    score = _score_question(results, relevant_sources=["inflation.md"])

    assert score["top_1_match"] is True
    assert score["top_3_match"] is True
    assert score["relevant_count"] == 1


def test_score_question_top_1_miss_but_top_3_hit():
    results = [
        {"source": "supply_and_demand.md", "chunk": 0, "preview": "...", "score": None},
        {"source": "gdp_growth.md", "chunk": 0, "preview": "...", "score": None},
    ]

    score = _score_question(results, relevant_sources=["gdp_growth.md"])

    assert score["top_1_match"] is False
    assert score["top_3_match"] is True
    assert score["relevant_count"] == 1


def test_score_question_no_match_at_all():
    results = [{"source": "trade_and_exchange_rates.md", "chunk": 0, "preview": "...", "score": None}]

    score = _score_question(results, relevant_sources=["inflation.md"])

    assert score["top_1_match"] is False
    assert score["top_3_match"] is False
    assert score["relevant_count"] == 0


def test_score_question_counts_multiple_relevant_sources():
    results = [
        {"source": "inflation.md", "chunk": 0, "preview": "...", "score": None},
        {"source": "unemployment.md", "chunk": 0, "preview": "...", "score": None},
        {"source": "gdp_growth.md", "chunk": 0, "preview": "...", "score": None},
    ]

    score = _score_question(results, relevant_sources=["inflation.md", "unemployment.md"])

    assert score["relevant_count"] == 2


_SAMPLE_QUESTIONS = [
    {"id": "a", "question": "What is inflation?", "relevant_sources": ["inflation.md"]},
    {"id": "b", "question": "What is GDP?", "relevant_sources": ["gdp_growth.md"]},
]


def test_evaluate_backend_returns_none_when_every_question_errors():
    error_result = [{"source": "chroma_error", "chunk": 0, "preview": "not implemented", "score": None}]

    with patch("evaluation.compare_retrievers._retrieve_with_backend", return_value=error_result):
        summary = evaluate_backend("chroma", _SAMPLE_QUESTIONS)

    assert summary is None


def test_evaluate_backend_computes_averages_across_questions():
    def fake_retrieve(backend, query, top_k=5):
        if query == "What is inflation?":
            return [{"source": "inflation.md", "chunk": 0, "preview": "...", "score": None}]
        return [{"source": "supply_and_demand.md", "chunk": 0, "preview": "...", "score": None}]

    with patch("evaluation.compare_retrievers._retrieve_with_backend", side_effect=fake_retrieve):
        summary = evaluate_backend("keyword", _SAMPLE_QUESTIONS)

    assert summary["backend"] == "keyword"
    assert summary["questions_evaluated"] == 2
    assert summary["top_1_source_match"] == 0.5  # 1 of 2 questions matched
    assert summary["top_3_source_match"] == 0.5
    assert summary["avg_relevant_results"] == 0.5


def test_evaluate_backend_excludes_individual_errors_from_the_average_not_as_zero():
    """A backend that errors on only some questions shouldn't be punished as if it
    retrieved the wrong thing — those questions are excluded, not scored as 0."""
    error_result = [{"source": "pinecone_error", "chunk": 0, "preview": "boom", "score": None}]

    def fake_retrieve(backend, query, top_k=5):
        if query == "What is inflation?":
            return error_result
        return [{"source": "gdp_growth.md", "chunk": 0, "preview": "...", "score": None}]

    with patch("evaluation.compare_retrievers._retrieve_with_backend", side_effect=fake_retrieve):
        summary = evaluate_backend("pinecone", _SAMPLE_QUESTIONS)

    assert summary["questions_evaluated"] == 1  # only the non-error question counted
    assert summary["top_1_source_match"] == 1.0


def test_run_comparison_skips_unavailable_backends_and_keeps_available_ones():
    def fake_retrieve(backend, query, top_k=5):
        if backend == "keyword":
            return [{"source": "inflation.md", "chunk": 0, "preview": "...", "score": None}]
        return [{"source": f"{backend}_error", "chunk": 0, "preview": "not available", "score": None}]

    with patch("evaluation.compare_retrievers._retrieve_with_backend", side_effect=fake_retrieve):
        summaries, skipped = run_comparison(_SAMPLE_QUESTIONS)

    assert [s["backend"] for s in summaries] == ["keyword"]
    assert set(skipped) == {"chroma", "pinecone"}


def test_print_comparison_table_runs_without_error(capsys):
    summaries = [
        {"backend": "keyword", "questions_evaluated": 10, "top_1_source_match": 0.7, "top_3_source_match": 1.0, "avg_relevant_results": 2.5}
    ]

    print_comparison_table(summaries)

    output = capsys.readouterr().out
    assert "keyword" in output
    assert "70.0%" in output
    assert "100.0%" in output
    assert "2.50" in output


def test_print_comparison_table_handles_no_available_backends(capsys):
    print_comparison_table([])

    output = capsys.readouterr().out
    assert "No retrieval backends were available" in output
