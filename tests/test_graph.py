from src.graph.graph import build_graph


def test_general_qa_question_returns_answer():
    graph = build_graph()
    result = graph.invoke({"question": "What is inflation?"})

    assert result["question_valid"] is True
    assert result["econ_topic"] is True
    assert result["answer"]


def test_off_topic_question_is_rejected():
    graph = build_graph()
    result = graph.invoke({"question": "What is your favorite pizza topping?"})

    assert result.get("econ_topic") is False
    assert "economics" in result["answer"].lower()


def test_calculation_question_runs_calculator_node():
    graph = build_graph()
    result = graph.invoke(
        {"question": "What is the real interest rate if the nominal rate is 5% and inflation is 3%?"}
    )

    assert result.get("needs_calculation") is True
    assert "2.00%" in result.get("calculation_result", "")


def test_prediction_question_is_blocked_before_retrieval():
    graph = build_graph()
    result = graph.invoke({"question": "Will inflation go up next year?"})

    assert result.get("blocked") is True
    assert result.get("documents") is None
    assert "predict" in result["answer"].lower()


def test_policy_advice_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should the Fed cut interest rates?"})

    assert result.get("query_type") == "prediction_or_policy_advice"
    assert "policy" in result["answer"].lower()
