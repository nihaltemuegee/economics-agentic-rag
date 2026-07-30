"""Lightweight client for the FRED (Federal Reserve Economic Data) API.

No heavy dependencies — just `requests` to call the API and `python-dotenv`
to load FRED_API_KEY from a local .env file. Get a free API key at
https://fred.stlouisfed.org/docs/api/api_key.html.
"""

from __future__ import annotations

import os

import requests
from dotenv import load_dotenv

load_dotenv()

FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

# Common FRED series IDs.
CPIAUCSL = "CPIAUCSL"  # US Consumer Price Index, all urban consumers
UNRATE = "UNRATE"  # US unemployment rate
FEDFUNDS = "FEDFUNDS"  # Federal funds rate
GDP = "GDP"  # US GDP

# The exact placeholder value shipped in .env.example — if this is still in
# place, the key was never actually configured.
PLACEHOLDER_API_KEY = "your_fred_api_key_here"


def fetch_fred_series(series_id: str, start_date: str | None = None, end_date: str | None = None) -> dict:
    """Fetch observations for a FRED series, as a plain dict.

    `series_id` is a FRED series ID — see the constants above, or search the
    full catalog at https://fred.stlouisfed.org/.
    `start_date`/`end_date`, if given, are "YYYY-MM-DD" strings that narrow
    the range of observations returned; omit either to get the full history.

    On success, returns:
        {
            "series_id": "UNRATE",
            "observations": [{"date": "2023-01-01", "value": 3.4}, ...],
        }

    On any failure — a missing or unconfigured FRED_API_KEY, a network error,
    an invalid series ID, or no published data — returns a dict with an
    "error" key and an empty "observations" list, instead of raising.
    Callers can check `"error" in result`.

    A missing key and the literal placeholder value from .env.example
    (PLACEHOLDER_API_KEY) are both treated as "not configured" and rejected
    before any request is made — the FRED API is never called with a key
    that's certain to be invalid.
    """
    api_key = os.getenv("FRED_API_KEY")
    if not api_key or api_key.strip() == PLACEHOLDER_API_KEY:
        return {
            "series_id": series_id,
            "error": "FRED_API_KEY is not configured. Add a real key to your .env file.",
            "observations": [],
        }

    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    if start_date is not None:
        params["observation_start"] = start_date
    if end_date is not None:
        params["observation_end"] = end_date

    try:
        response = requests.get(FRED_BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return {
            "series_id": series_id,
            "error": f"Network error while calling the FRED API: {exc}",
            "observations": [],
        }
    except ValueError:
        return {
            "series_id": series_id,
            "error": "FRED API returned a response that wasn't valid JSON.",
            "observations": [],
        }

    raw_observations = payload.get("observations")
    if not raw_observations:
        return {
            "series_id": series_id,
            "error": f"No observations returned for series '{series_id}'.",
            "observations": [],
        }

    # FRED marks a missing/not-yet-published data point with the literal
    # string "." instead of omitting it or using null.
    observations = [
        {"date": obs["date"], "value": float(obs["value"])}
        for obs in raw_observations
        if obs.get("value") not in (None, ".")
    ]

    if not observations:
        return {
            "series_id": series_id,
            "error": f"No published values for series '{series_id}' in the requested range.",
            "observations": [],
        }

    return {"series_id": series_id, "observations": observations}


if __name__ == "__main__":
    # Example: US unemployment rate for 2023.
    result = fetch_fred_series(UNRATE, start_date="2023-01-01", end_date="2023-12-01")
    print(result)
