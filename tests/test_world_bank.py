from unittest.mock import Mock, patch

import requests

from src.tools import world_bank

SAMPLE_PAYLOAD = [
    {"page": 1, "pages": 1, "per_page": 1, "total": 1},
    [
        {
            "indicator": {"id": "FP.CPI.TOTL.ZG", "value": "Inflation, consumer prices (annual %)"},
            "country": {"id": "US", "value": "United States"},
            "value": 3.4,
            "date": "2023",
        }
    ],
]

SAMPLE_SERIES_PAYLOAD = [
    {"page": 1, "pages": 1, "per_page": 100, "total": 3},
    [
        {"indicator": {"id": "FP.CPI.TOTL.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": 5.9, "date": "2023"},
        {"indicator": {"id": "FP.CPI.TOTL.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": None, "date": "2022"},
        {"indicator": {"id": "FP.CPI.TOTL.ZG"}, "country": {"id": "DE", "value": "Germany"}, "value": 3.1, "date": "2021"},
    ],
]


def _mock_response(payload, ok=True):
    mock = Mock()
    mock.json.return_value = payload
    mock.raise_for_status.side_effect = None if ok else requests.HTTPError("404 Client Error")
    return mock


def test_fetch_world_bank_indicator_returns_clean_dict():
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)):
        result = world_bank.fetch_world_bank_indicator("USA", world_bank.INFLATION)

    assert result["country"] == "United States"
    assert result["country_code"] == "USA"
    assert result["indicator_code"] == world_bank.INFLATION
    assert result["data"] == [{"year": "2023", "value": 3.4}]
    assert isinstance(result, dict)


def test_fetch_world_bank_indicator_uses_mrnev_when_no_year_range_given():
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        world_bank.fetch_world_bank_indicator("USA", world_bank.INFLATION)

    params = mock_get.call_args.kwargs["params"]
    assert params["mrnev"] == 1
    assert "date" not in params


def test_fetch_world_bank_indicator_with_year_range_passes_date_param():
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD)) as mock_get:
        world_bank.fetch_world_bank_indicator("USA", world_bank.INFLATION, start_year=2020, end_year=2023)

    params = mock_get.call_args.kwargs["params"]
    assert params["date"] == "2020:2023"


def test_fetch_world_bank_indicator_skips_null_values_and_sorts_by_year():
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_SERIES_PAYLOAD)):
        result = world_bank.fetch_world_bank_indicator("DEU", world_bank.INFLATION, start_year=2021, end_year=2023)

    assert result["data"] == [
        {"year": "2021", "value": 3.1},
        {"year": "2023", "value": 5.9},
    ]


def test_fetch_world_bank_indicator_handles_empty_data():
    empty_payload = [{"page": 1, "pages": 1, "per_page": 1, "total": 0}, []]
    with patch.object(world_bank.requests, "get", return_value=_mock_response(empty_payload)):
        result = world_bank.fetch_world_bank_indicator("XXX", world_bank.INFLATION)

    assert "error" in result
    assert result["country_code"] == "XXX"


def test_fetch_world_bank_indicator_handles_invalid_country_message():
    error_payload = [{"message": [{"id": "120", "key": "Invalid value"}]}]
    with patch.object(world_bank.requests, "get", return_value=_mock_response(error_payload)):
        result = world_bank.fetch_world_bank_indicator("ZZZ", world_bank.INFLATION)

    assert "error" in result


def test_fetch_world_bank_indicator_handles_network_error():
    with patch.object(world_bank.requests, "get", side_effect=requests.ConnectionError("boom")):
        result = world_bank.fetch_world_bank_indicator("USA", world_bank.INFLATION)

    assert "error" in result


def test_fetch_world_bank_indicator_handles_http_error():
    with patch.object(world_bank.requests, "get", return_value=_mock_response(SAMPLE_PAYLOAD, ok=False)):
        result = world_bank.fetch_world_bank_indicator("USA", world_bank.INFLATION)

    assert "error" in result


def test_resolve_country_code():
    assert world_bank.resolve_country_code("Germany") == "DEU"
    assert world_bank.resolve_country_code("  united states ") == "USA"
    assert world_bank.resolve_country_code("nowhere") is None


def test_indicator_constants():
    assert world_bank.GDP_CURRENT_USD == "NY.GDP.MKTP.CD"
    assert world_bank.GDP_GROWTH == "NY.GDP.MKTP.KD.ZG"
    assert world_bank.INFLATION == "FP.CPI.TOTL.ZG"
    assert world_bank.UNEMPLOYMENT == "SL.UEM.TOTL.ZS"
