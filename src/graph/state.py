from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class EconomicsAgentState(TypedDict, total=False):
    question: str

    question_valid: bool
    question_status: Annotated[list[str], operator.add]

    # One of: concept_explanation, country_comparison, time_series,
    # fred_time_series, policy_question, unsafe_prediction, unknown.
    query_type: str
    blocked: bool

    needs_calculation: bool
    calculation_result: Optional[str]

    # A World Bank result is a formatted string; a FRED result is a dict
    # ({"source": "FRED", "series_id": ..., "observations": [...]} or an
    # {"error": ...} dict) — see fred_lookup() in nodes.py.
    data_result: Optional[Any]

    # JSON-ready line chart payload (see src/tools/chart_utils.py), only set
    # for a single-series time-series result with 2+ data points — None
    # otherwise, including on any tool error or missing API key.
    chart: Optional[dict]

    documents: list[Any]
    evidence: list[dict]

    answer: str
    answer_valid: bool
    answer_status: Annotated[list[str], operator.add]
