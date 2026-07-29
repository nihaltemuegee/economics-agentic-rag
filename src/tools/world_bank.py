"""Live economic indicators from the World Bank Open Data API.

No API key is required. This is intentionally a thin wrapper around a
single REST endpoint so it's easy to read and easy to swap for a different
data source (e.g. FRED) later.
"""

from __future__ import annotations

import requests

WORLD_BANK_BASE_URL = "https://api.worldbank.org/v2"

# A small set of common countries. Add more as needed.
COUNTRY_CODES = {
    "united states": "USA",
    "us": "USA",
    "usa": "USA",
    "united kingdom": "GBR",
    "uk": "GBR",
    "germany": "DEU",
    "japan": "JPN",
    "china": "CHN",
    "india": "IND",
    "france": "FRA",
    "brazil": "BRA",
    "canada": "CAN",
    "australia": "AUS",
    "mexico": "MEX",
    "south africa": "ZAF",
}

INDICATORS = {
    "inflation": ("FP.CPI.TOTL.ZG", "Inflation, consumer prices (annual %)"),
    "gdp_growth": ("NY.GDP.MKTP.KD.ZG", "GDP growth (annual %)"),
    "unemployment": ("SL.UEM.TOTL.ZS", "Unemployment, total (% of labor force)"),
}


def extract_country(question: str) -> str:
    """Return the World Bank country name found in `question`, defaulting to the US."""
    question_lower = question.lower()
    for name in COUNTRY_CODES:
        if name in question_lower:
            return name
    return "united states"


def _fetch_indicator(country_code: str, indicator_code: str) -> dict:
    url = f"{WORLD_BANK_BASE_URL}/country/{country_code}/indicator/{indicator_code}"
    params = {"format": "json", "per_page": 1, "mrnev": 1}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()

    if len(payload) < 2 or not payload[1]:
        raise ValueError(f"No data returned for indicator {indicator_code}.")

    record = payload[1][0]
    return {
        "country": record["country"]["value"],
        "year": record["date"],
        "value": record["value"],
    }


def get_indicator(country: str, indicator: str) -> dict:
    """Fetch the most recent value for `indicator` ("inflation", "gdp_growth",
    or "unemployment") for `country`. Raises ValueError on unknown inputs and
    requests.RequestException on network failures.
    """
    if indicator not in INDICATORS:
        raise ValueError(f"Unknown indicator '{indicator}'. Choose from: {list(INDICATORS)}")

    country_code = COUNTRY_CODES.get(country.lower())
    if country_code is None:
        raise ValueError(f"Unknown country '{country}'. Choose from: {list(COUNTRY_CODES)}")

    indicator_code, description = INDICATORS[indicator]
    result = _fetch_indicator(country_code, indicator_code)
    result["indicator"] = description
    return result
