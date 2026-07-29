"""Lightweight client for the World Bank Open Data API.

No API key and no heavy dependencies required — just `requests`. Returns
plain Python dicts, never a DataFrame, so nothing else in this project needs
pandas.

Full indicator catalog: https://data.worldbank.org/indicator
"""

from __future__ import annotations

import requests

WORLD_BANK_BASE_URL = "https://api.worldbank.org/v2"

# Common indicator codes used by the agent's graph.
GDP_CURRENT_USD = "NY.GDP.MKTP.CD"
GDP_GROWTH = "NY.GDP.MKTP.KD.ZG"
INFLATION = "FP.CPI.TOTL.ZG"
UNEMPLOYMENT = "SL.UEM.TOTL.ZS"

# A small set of common countries mapped to their World Bank (ISO 3166-1
# alpha-3) country codes. Add more as needed.
COUNTRY_CODES = {
    "united states": "USA",
    "us": "USA",
    "usa": "USA",
    "united kingdom": "GBR",
    "uk": "GBR",
    "germany": "DEU",
    "turkey": "TUR",
    "italy": "ITA",
    "spain": "ESP",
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


def resolve_country_code(country_name: str) -> str | None:
    """Translate a plain-English country name (e.g. "Germany") to its World Bank code."""
    return COUNTRY_CODES.get(country_name.strip().lower())


def fetch_world_bank_indicator(
    country_code: str,
    indicator_code: str,
    start_year: int | None = None,
    end_year: int | None = None,
) -> dict:
    """Fetch one World Bank indicator for one country, as a plain dict.

    `country_code` is a World Bank/ISO3 country code, e.g. "USA", "GBR", "DEU".
    `indicator_code` is a World Bank indicator code — see the constants above,
    or the full catalog at https://data.worldbank.org/indicator.

    If `start_year` and `end_year` are both given, returns every published
    value in that range (inclusive), oldest first — useful for a time series.
    If either is omitted, returns only the single most recent published value.

    On success, returns:
        {
            "country": "Germany",
            "country_code": "DEU",
            "indicator_code": "FP.CPI.TOTL.ZG",
            "data": [{"year": "2022", "value": 6.9}, {"year": "2023", "value": 5.9}],
        }

    On any failure (network error, bad country/indicator code, no published
    data), returns a dict with an "error" key describing what went wrong,
    instead of raising — callers can check `"error" in result`.
    """
    url = f"{WORLD_BANK_BASE_URL}/country/{country_code}/indicator/{indicator_code}"

    # format=json asks for JSON instead of the API's default XML. per_page=100
    # is generous enough for any realistic year range without paging.
    params = {"format": "json", "per_page": 100}
    if start_year is not None and end_year is not None:
        params["date"] = f"{start_year}:{end_year}"
    else:
        # mrnev=1 ("most recent non-empty value") returns a single
        # already-populated data point instead of paging through years that
        # might have null values.
        params["mrnev"] = 1

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return {
            "error": f"Network error while calling the World Bank API: {exc}",
            "country_code": country_code,
            "indicator_code": indicator_code,
        }
    except ValueError:
        return {
            "error": "World Bank API returned a response that wasn't valid JSON.",
            "country_code": country_code,
            "indicator_code": indicator_code,
        }

    # A successful response is always a 2-element list: [metadata, data_points].
    # An invalid country/indicator code, or one with no published data,
    # produces a shorter list or an empty data_points array.
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        return {
            "error": f"No data returned for indicator '{indicator_code}' in '{country_code}'.",
            "country_code": country_code,
            "indicator_code": indicator_code,
        }

    records = payload[1]
    data_points = [
        {"year": record["date"], "value": record["value"]}
        for record in records
        if record.get("value") is not None
    ]

    if not data_points:
        return {
            "error": (
                f"No published values for indicator '{indicator_code}' in "
                f"'{country_code}' in the requested range."
            ),
            "country_code": country_code,
            "indicator_code": indicator_code,
        }

    data_points.sort(key=lambda point: point["year"])

    return {
        "country": records[0]["country"]["value"],
        "country_code": country_code,
        "indicator_code": indicator_code,
        "data": data_points,
    }


if __name__ == "__main__":
    # Example 1: most recent US inflation reading.
    inflation = fetch_world_bank_indicator("USA", INFLATION)
    print(inflation)

    # Example 2: German GDP growth, 2018 through 2023.
    gdp_growth = fetch_world_bank_indicator("DEU", GDP_GROWTH, start_year=2018, end_year=2023)
    print(gdp_growth)
