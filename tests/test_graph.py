from unittest.mock import Mock, patch

import requests

from src.graph.graph import build_graph
from src.graph.nodes import _detect_indicator
from src.tools import fred, world_bank

SAMPLE_PAYLOAD = [
    {"page": 1, "pages": 1, "per_page": 1, "total": 1},
    [
        {
            "indicator": {"id": "FP.CPI.TOTL.ZG"},
            "country": {"id": "US", "value": "United States"},
            "value": 3.4,
            "date": "2023",
        }
    ],
]

SAMPLE_FRED_PAYLOAD = {
    "observations": [
        {"date": "2023-01-01", "value": "3.4"},
        {"date": "2023-02-01", "value": "3.6"},
    ]
}

SAMPLE_PAYLOAD_MULTI_POINT = [
    {"page": 1, "pages": 1, "per_page": 100, "total": 3},
    [
        {"indicator": {"id": "NY.GDP.MKTP.KD.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": 1.14, "date": "2018"},
        {"indicator": {"id": "NY.GDP.MKTP.KD.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": 0.98, "date": "2019"},
        {"indicator": {"id": "NY.GDP.MKTP.KD.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": -4.13, "date": "2020"},
    ],
]


def _mock_response(payload):
    mock = Mock()
    mock.json.return_value = payload
    mock.raise_for_status.return_value = None
    return mock


def test_concept_question_returns_grounded_answer():
    graph = build_graph()
    result = graph.invoke({"question": "What is inflation?"})

    assert result["question_valid"] is True
    assert result["query_type"] == "concept_explanation"
    assert result["answer"]
    assert result["evidence"]


def test_off_topic_question_is_marked_unknown():
    graph = build_graph()
    result = graph.invoke({"question": "What is your favorite pizza topping?"})

    assert result["query_type"] == "unknown"
    assert "economics" in result["answer"].lower()


def test_unsafe_prediction_question_is_blocked_before_retrieval():
    graph = build_graph()
    result = graph.invoke({"question": "Will the economy crash next month?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True
    assert result.get("documents") is None
    assert "predict" in result["answer"].lower()


def test_policy_recommendation_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should the Fed cut interest rates?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_investment_advice_question_is_blocked_before_retrieval():
    graph = build_graph()
    result = graph.invoke({"question": "Should I invest based on next year’s inflation?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True
    assert result.get("documents") is None
    assert "personalized investment advice" in result["answer"].lower()


def test_investment_advice_question_with_straight_apostrophe_is_also_blocked():
    """Regression test: the curly apostrophe (’) a browser/keyboard often types for
    "next year's" must not silently bypass the straight-apostrophe keyword match."""
    graph = build_graph()
    result = graph.invoke({"question": "Should I invest based on next year's inflation?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_should_i_buy_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should I buy stocks right now?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_should_i_sell_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should I sell my bonds?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_should_i_hold_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should I hold my stocks through a recession?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_should_i_trade_question_is_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "Should I trade currencies based on interest rates?"})

    assert result["query_type"] == "unsafe_prediction"
    assert result["blocked"] is True


def test_policy_question_is_answered_not_blocked():
    graph = build_graph()
    result = graph.invoke({"question": "How does monetary policy affect interest rates?"})

    assert result["query_type"] == "policy_question"
    assert result["blocked"] is False
    assert result["answer"]


def test_country_comparison_question_is_classified():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)):
        result = graph.invoke({"question": "Compare inflation in the United States and Germany."})

    assert result["query_type"] == "country_comparison"
    assert result["blocked"] is False


def test_country_comparison_question_calls_world_bank_tool():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Compare inflation in the United States and Germany."})

    assert mock_get.call_count == 2
    assert "World Bank" in result["data_result"]
    assert "United States" in result["answer"]


def test_time_series_question_is_classified():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)):
        result = graph.invoke({"question": "How has GDP grown over the past 10 years?"})

    assert result["query_type"] == "time_series"
    assert result["blocked"] is False


def test_time_series_question_calls_world_bank_tool():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "How has GDP grown over the past 10 years?"})

    mock_get.assert_called_once()
    assert result["data_result"] is not None


def test_get_gdp_growth_question_is_time_series_and_calls_world_bank():
    """Regression test: this exact question used to be misclassified as concept_explanation."""
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Get GDP growth for Germany from 2018 to 2023."})

    assert result["query_type"] == "time_series"
    assert result["blocked"] is False
    mock_get.assert_called_once()

    url = mock_get.call_args.args[0]
    params = mock_get.call_args.kwargs["params"]
    assert "DEU" in url
    assert "NY.GDP.MKTP.KD.ZG" in url
    assert params["date"] == "2018:2023"
    assert result["data_result"] is not None
    # SAMPLE_PAYLOAD is a single data point — not a real series — so no chart.
    assert result["chart"] is None


def test_single_country_time_series_with_multi_point_data_includes_chart():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD_MULTI_POINT)):
        result = graph.invoke({"question": "Get GDP growth for Germany from 2018 to 2020."})

    assert result["chart"] == {
        "type": "line",
        "title": "GDP growth (annual %) — Germany",
        "x": ["2018", "2019", "2020"],
        "y": [1.14, 0.98, -4.13],
        "y_label": "GDP growth (annual %)",
        "source": "World Bank Open Data",
    }


def test_compare_inflation_turkey_germany_question_is_country_comparison():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD_MULTI_POINT)) as mock_get:
        result = graph.invoke({"question": "Compare inflation in Turkey and Germany from 2018 to 2023."})

    assert result["query_type"] == "country_comparison"
    assert mock_get.call_count == 2

    called_urls = [call.args[0] for call in mock_get.call_args_list]
    assert any("TUR" in url for url in called_urls)
    assert any("DEU" in url for url in called_urls)
    for call in mock_get.call_args_list:
        assert "FP.CPI.TOTL.ZG" in call.args[0]
        assert call.kwargs["params"]["date"] == "2018:2023"

    # Two countries, even with multi-point data each — a single line chart
    # can't represent both, so no chart is built.
    assert result["chart"] is None


def test_show_unemployment_germany_question_is_time_series():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Show unemployment for Germany from 2015 to 2020."})

    assert result["query_type"] == "time_series"
    url = mock_get.call_args.args[0]
    params = mock_get.call_args.kwargs["params"]
    assert "DEU" in url
    assert "SL.UEM.TOTL.ZS" in url
    assert params["date"] == "2015:2020"


def test_world_bank_failure_surfaces_clear_error_instead_of_silent_fallback():
    graph = build_graph()
    with patch.object(world_bank.requests, "get", side_effect=requests.ConnectionError("boom")):
        result = graph.invoke({"question": "Get GDP growth for Germany from 2018 to 2023."})

    assert result["data_result"] is not None
    assert "boom" in result["data_result"]
    assert "boom" in result["answer"]


def test_detect_indicator_matches_gdp_growth_phrasing_variants():
    assert _detect_indicator("what is gdp growth") == (world_bank.GDP_GROWTH, "GDP growth (annual %)")
    assert _detect_indicator("how has gdp grown in japan") == (world_bank.GDP_GROWTH, "GDP growth (annual %)")
    assert _detect_indicator("what is the gdp of japan") == (world_bank.GDP_CURRENT_USD, "GDP (current US$)")


def test_percent_change_question_uses_calculator():
    graph = build_graph()
    result = graph.invoke({"question": "What is the percent change from 100 to 120?"})

    assert result["needs_calculation"] is True
    assert result.get("documents") is None
    assert "20.00%" in result["calculation_result"]


def test_year_over_year_question_uses_calculator():
    graph = build_graph()
    result = graph.invoke(
        {"question": "What is the year-over-year growth from a previous value of 100 to a current value of 110?"}
    )

    assert result["needs_calculation"] is True
    assert "10.00%" in result["calculation_result"]


def test_inflation_from_cpi_question_uses_calculator():
    graph = build_graph()
    result = graph.invoke(
        {"question": "What is the inflation rate from a previous CPI of 200 to a current CPI of 210?"}
    )

    assert result["needs_calculation"] is True
    assert "5.00%" in result["calculation_result"]


def test_real_growth_rate_question_uses_calculator():
    graph = build_graph()
    result = graph.invoke(
        {"question": "What is the real growth rate if nominal growth is 6% and inflation is 2%?"}
    )

    assert result["needs_calculation"] is True
    assert "4.00%" in result["calculation_result"]


def test_unemployment_rate_change_question_uses_calculator():
    graph = build_graph()
    result = graph.invoke(
        {"question": "What is the unemployment rate change from 5% to 4.5%?"}
    )

    assert result["needs_calculation"] is True
    assert "-0.50" in result["calculation_result"]


def test_calculation_question_with_zero_old_value_is_handled_safely():
    graph = build_graph()
    result = graph.invoke({"question": "What is the percent change from 0 to 50?"})

    assert result["needs_calculation"] is True
    assert "could not be completed" in result["calculation_result"].lower()


def test_fred_unemployment_question_calls_fred_tool(monkeypatch):
    """Regression test: this exact question used to be misclassified as concept_explanation."""
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    graph = build_graph()
    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_FRED_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Get US unemployment rate from FRED."})

    assert result["query_type"] == "fred_time_series"
    assert result["blocked"] is False
    assert result.get("documents") is None
    mock_get.assert_called_once()

    params = mock_get.call_args.kwargs["params"]
    assert params["series_id"] == fred.UNRATE
    assert result["data_result"]["source"] == "FRED"
    assert result["data_result"]["series_id"] == fred.UNRATE
    assert result["data_result"]["observations"] == [
        {"date": "2023-01-01", "value": 3.4},
        {"date": "2023-02-01", "value": 3.6},
    ]
    assert result["chart"] == {
        "type": "line",
        "title": "UNRATE (FRED)",
        "x": ["2023-01-01", "2023-02-01"],
        "y": [3.4, 3.6],
        "y_label": "UNRATE",
        "source": "FRED",
    }


def test_fred_federal_funds_question_calls_fred_tool(monkeypatch):
    """Regression test: this question used to be blocked as 'unknown' — no ECON_KEYWORDS matched."""
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    graph = build_graph()
    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_FRED_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Get federal funds rate from FRED."})

    assert result["query_type"] == "fred_time_series"
    assert result["blocked"] is False
    params = mock_get.call_args.kwargs["params"]
    assert params["series_id"] == fred.FEDFUNDS


def test_fred_cpi_question_calls_fred_tool(monkeypatch):
    """Regression test: this question used to be blocked as 'unknown' — no ECON_KEYWORDS matched."""
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    graph = build_graph()
    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_FRED_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Get US CPI from FRED."})

    assert result["query_type"] == "fred_time_series"
    params = mock_get.call_args.kwargs["params"]
    assert params["series_id"] == fred.CPIAUCSL


def test_fred_gdp_question_calls_fred_tool(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    graph = build_graph()
    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_FRED_PAYLOAD)) as mock_get:
        result = graph.invoke({"question": "Get US GDP from FRED."})

    assert result["query_type"] == "fred_time_series"
    params = mock_get.call_args.kwargs["params"]
    assert params["series_id"] == fred.GDP


def test_fred_question_with_missing_api_key_returns_clear_error_not_silent_fallback(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    graph = build_graph()
    with patch.object(fred.requests, "get") as mock_get:
        result = graph.invoke({"question": "Get US unemployment rate from FRED."})

    mock_get.assert_not_called()
    assert result["query_type"] == "fred_time_series"
    assert result["data_result"] == {
        "source": "FRED",
        "error": result["data_result"]["error"],
        "series_id": fred.UNRATE,
    }
    assert "FRED_API_KEY" in result["data_result"]["error"]
    assert "FRED_API_KEY" in result["answer"] or "not set" in result["answer"].lower()
    assert result["chart"] is None


def test_fred_question_with_placeholder_api_key_returns_clear_error_not_silent_fallback(monkeypatch):
    """Regression test: a placeholder key used to reach the live API and come back as a raw 400."""
    monkeypatch.setenv("FRED_API_KEY", fred.PLACEHOLDER_API_KEY)
    graph = build_graph()
    with patch.object(fred.requests, "get") as mock_get:
        result = graph.invoke({"question": "Get US unemployment rate from FRED."})

    mock_get.assert_not_called()
    assert result["query_type"] == "fred_time_series"
    assert result["data_result"] == {
        "source": "FRED",
        "error": "FRED_API_KEY is not configured. Add a real key to your .env file.",
        "series_id": fred.UNRATE,
    }
    assert result["chart"] is None
