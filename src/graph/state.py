from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class EconomicsAgentState(TypedDict, total=False):
    question: str

    question_valid: bool
    question_status: Annotated[list[str], operator.add]

    # One of: concept_explanation, country_comparison, time_series,
    # policy_question, unsafe_prediction, unknown.
    query_type: str
    blocked: bool

    needs_calculation: bool
    calculation_result: Optional[str]

    data_result: Optional[str]

    documents: list[Any]
    evidence: list[dict]

    answer: str
    answer_valid: bool
    answer_status: Annotated[list[str], operator.add]
