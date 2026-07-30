from unittest.mock import Mock, patch

import requests

from src.tools import fred

SAMPLE_PAYLOAD = {
    "observations": [
        {"realtime_start": "2026-01-01", "realtime_end": "2026-01-01", "date": "2023-01-01", "value": "3.4"},
        {"realtime_start": "2026-01-01", "realtime_end": "2026-01-01", "date": "2023-02-01", "value": "3.6"},
    ]
}

SAMPLE_PAYLOAD_WITH_MISSING_VALUE = {
    "observations": [
        {"date": "2023-01-01", "value": "3.4"},
        {"date": "2023-02-01", "value": "."},
        {"date": "2023-03-01", "value": "3.5"},
    ]
}


def _mock_response(payload, ok=True):
    mock = Mock()
    mock.json.return_value = payload
    mock.raise_for_status.side_effect = None if ok else requests.HTTPError("400 Client Error")
    return mock


def test_fetch_fred_series_returns_clean_list(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")

    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)):
        result = fred.fetch_fred_series(fred.UNRATE)

    assert result["series_id"] == fred.UNRATE
    assert "error" not in result
    assert result["observations"] == [
        {"date": "2023-01-01", "value": 3.4},
        {"date": "2023-02-01", "value": 3.6},
    ]


def test_fetch_fred_series_missing_api_key_returns_graceful_error(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    with patch.object(fred.requests, "get") as mock_get:
        result = fred.fetch_fred_series(fred.UNRATE)

    mock_get.assert_not_called()
    assert result == {
        "series_id": fred.UNRATE,
        "error": "FRED_API_KEY is not configured. Add a real key to your .env file.",
        "observations": [],
    }


def test_fetch_fred_series_placeholder_api_key_returns_graceful_error_without_calling_api(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", fred.PLACEHOLDER_API_KEY)

    with patch.object(fred.requests, "get") as mock_get:
        result = fred.fetch_fred_series(fred.CPIAUCSL)

    mock_get.assert_not_called()
    assert result == {
        "series_id": fred.CPIAUCSL,
        "error": "FRED_API_KEY is not configured. Add a real key to your .env file.",
        "observations": [],
    }


def test_fetch_fred_series_placeholder_api_key_with_surrounding_whitespace_is_still_caught(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", f"  {fred.PLACEHOLDER_API_KEY}  ")

    with patch.object(fred.requests, "get") as mock_get:
        result = fred.fetch_fred_series(fred.UNRATE)

    mock_get.assert_not_called()
    assert "error" in result


def test_fetch_fred_series_passes_date_range_params(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")

    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        fred.fetch_fred_series(fred.CPIAUCSL, start_date="2023-01-01", end_date="2023-12-31")

    params = mock_get.call_args.kwargs["params"]
    assert params["series_id"] == fred.CPIAUCSL
    assert params["api_key"] == "test-key"
    assert params["observation_start"] == "2023-01-01"
    assert params["observation_end"] == "2023-12-31"


def test_fetch_fred_series_skips_missing_values(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")

    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD_WITH_MISSING_VALUE)):
        result = fred.fetch_fred_series(fred.UNRATE)

    assert result["observations"] == [
        {"date": "2023-01-01", "value": 3.4},
        {"date": "2023-03-01", "value": 3.5},
    ]


def test_fetch_fred_series_handles_empty_observations(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")

    with patch.object(fred.requests, "get", return_value=_mock_response({"observations": []})):
        result = fred.fetch_fred_series(fred.GDP)

    assert "error" in result
    assert result["observations"] == []


def test_fetch_fred_series_handles_network_error(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")

    with patch.object(fred.requests, "get", side_effect=requests.ConnectionError("boom")):
        result = fred.fetch_fred_series(fred.UNRATE)

    assert "error" in result
    assert "boom" in result["error"]
    assert result["observations"] == []


def test_fetch_fred_series_handles_http_error(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "bad-key")

    with patch.object(fred.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD, ok=False)):
        result = fred.fetch_fred_series(fred.UNRATE)

    assert "error" in result
    assert result["observations"] == []


def test_series_constants():
    assert fred.CPIAUCSL == "CPIAUCSL"
    assert fred.UNRATE == "UNRATE"
    assert fred.FEDFUNDS == "FEDFUNDS"
    assert fred.GDP == "GDP"
