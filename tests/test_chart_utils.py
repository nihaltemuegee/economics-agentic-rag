import json

import pytest

from src.tools.chart_utils import build_line_chart_payload


def test_build_line_chart_payload_returns_expected_shape():
    payload = build_line_chart_payload(
        title="US Unemployment Rate",
        x_values=["2021-01-01", "2022-01-01"],
        y_values=[6.3, 3.6],
        y_label="Unemployment rate (%)",
        source="FRED",
    )

    assert payload == {
        "type": "line",
        "title": "US Unemployment Rate",
        "x": ["2021-01-01", "2022-01-01"],
        "y": [6.3, 3.6],
        "y_label": "Unemployment rate (%)",
        "source": "FRED",
    }


def test_build_line_chart_payload_defaults_y_label_and_source_to_none():
    payload = build_line_chart_payload("Title", [1, 2], [3, 4])

    assert payload["y_label"] is None
    assert payload["source"] is None


def test_build_line_chart_payload_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        build_line_chart_payload("Title", [1, 2, 3], [1, 2])


def test_build_line_chart_payload_is_json_serializable():
    payload = build_line_chart_payload(
        "GDP growth — Germany", ["2020", "2021"], [1.1, 2.2], y_label="GDP growth (%)", source="World Bank Open Data"
    )

    # Should not raise — the whole point of this payload is that it's ready
    # to send straight back in an API response.
    json.dumps(payload)


def test_build_line_chart_payload_accepts_empty_series():
    payload = build_line_chart_payload("Title", [], [])

    assert payload["x"] == []
    assert payload["y"] == []
