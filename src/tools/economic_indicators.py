"""Lightweight client for the World Bank Open Data API.

No API key and no heavy dependencies required — just `requests`. This
module has two layers:

1. `fetch_indicator(country_code, indicator_code)` — a general-purpose,
   low-level function. Give it any World Bank country code (e.g. "USA")
   and any World Bank indicator code, and it returns the most recent
   published value. See the examples at the bottom of this file.
2. `get_indicator(country, indicator)` — a friendlier wrapper used by the
   graph's `economic_data_lookup` node. It accepts plain-English country
   names and a small set of named indicators ("inflation", "gdp_growth",
   "unemployment") and translates them to World Bank codes before calling
   `fetch_indicator`.

Full indicator catalog: https://data.worldbank.org/indicator
"""

from __future__ import annotations

import requests

WORLD_BANK_BASE_URL = "https://api.worldbank.org/v2"

# A small set of common countries mapped to their World Bank (ISO 3166-1
# alpha-3) country codes. Add more as needed.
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

# A small set of named indicators used by the agent's graph. Each maps to
# a World Bank indicator code and a human-readable description.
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


def fetch_indicator(country_code: str, indicator_code: str) -> dict:
    """Fetch the most recent published value for a World Bank indicator.

    `country_code` is a World Bank/ISO3 country code, e.g. "USA", "GBR", "DEU".
    `indicator_code` is a World Bank indicator code, e.g.:
      - "NY.GDP.MKTP.CD"  GDP (current US$)
      - "FP.CPI.TOTL.ZG"  Inflation, consumer prices (annual %)

    Returns a dict: {"country", "year", "value", "indicator_code"}.
    Raises ValueError if the API has no data for this country/indicator pair,
    and requests.RequestException on network or HTTP errors.
    """
    # The World Bank REST API is organized as /country/{country}/indicator/{indicator}.
    url = f"{WORLD_BANK_BASE_URL}/country/{country_code}/indicator/{indicator_code}"

    # format=json asks for JSON instead of the API's default XML.
    # per_page=1 + mrnev=1 ("most recent non-empty value") returns a single
    # already-populated data point instead of us having to page through
    # years that might have null values.
    params = {"format": "json", "per_page": 1, "mrnev": 1}

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()

    # The API always responds with a 2-element list: [metadata, data_points].
    # `data_points` is empty if the country/indicator combination is invalid
    # or simply has no published data.
    if len(payload) < 2 or not payload[1]:
        raise ValueError(f"No data returned for indicator '{indicator_code}' in '{country_code}'.")

    record = payload[1][0]
    return {
        "country": record["country"]["value"],
        "year": record["date"],
        "value": record["value"],
        "indicator_code": indicator_code,
    }


def get_indicator(country: str, indicator: str) -> dict:
    """Fetch a named indicator ("inflation", "gdp_growth", or "unemployment")
    for `country` (a plain-English name, e.g. "united states"). This is the
    wrapper the graph's `economic_data_lookup` node calls; it resolves the
    friendly names to World Bank codes and delegates to `fetch_indicator`.
    """
    if indicator not in INDICATORS:
        raise ValueError(f"Unknown indicator '{indicator}'. Choose from: {list(INDICATORS)}")

    country_code = COUNTRY_CODES.get(country.lower())
    if country_code is None:
        raise ValueError(f"Unknown country '{country}'. Choose from: {list(COUNTRY_CODES)}")

    indicator_code, description = INDICATORS[indicator]
    result = fetch_indicator(country_code, indicator_code)
    result["indicator"] = description
    return result


if __name__ == "__main__":
    # Example 1: GDP, current US$ (NY.GDP.MKTP.CD) for the United States.
    gdp = fetch_indicator("USA", "NY.GDP.MKTP.CD")
    print(f"US GDP ({gdp['year']}): ${gdp['value']:,.0f}")

    # Example 2: Inflation, consumer prices, annual % (FP.CPI.TOTL.ZG) for the United States.
    inflation = fetch_indicator("USA", "FP.CPI.TOTL.ZG")
    print(f"US inflation ({inflation['year']}): {inflation['value']:.2f}%")
