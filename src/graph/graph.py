from __future__ import annotations

from src.graph.engine import END, START, StateGraph

from src.graph.nodes import (
    classify_question,
    econ_calculator,
    fred_lookup,
    generate_answer,
    grade_documents,
    looks_like_calculation,
    out_of_scope_response,
    retrieve_econ_docs,
    safety_response,
    validate_answer,
    validate_question,
    world_bank_lookup,
)
from src.graph.state import EconomicsAgentState


def _valid_question_route(state: EconomicsAgentState) -> str:
    return "valid" if state.get("question_valid") else "invalid"


def _classify_route(state: EconomicsAgentState) -> str:
    query_type = state.get("query_type")
    question = state["question"].lower()
    if query_type == "unsafe_prediction":
        return "unsafe"
    # Checked before the "unknown" (off-topic) branch: a question that names a
    # supported calculation and gives numbers is economics-related by
    # definition, even if it doesn't happen to use one of the ECON_KEYWORDS.
    if looks_like_calculation(state["question"]):
        return "calculate"
    # An explicit "FRED" mention always wins, as a defensive backstop on top
    # of classify_question already setting query_type to fred_time_series.
    if "fred" in question or query_type == "fred_time_series":
        return "fred"
    if query_type == "unknown":
        return "unknown"
    return "continue"


def _needs_world_bank_route(state: EconomicsAgentState) -> str:
    return "lookup" if state.get("query_type") in ("country_comparison", "time_series") else "generate"


def build_graph():
    workflow = StateGraph(EconomicsAgentState)

    workflow.add_node("validate_question", validate_question)
    workflow.add_node("classify_question", classify_question)
    workflow.add_node("safety_response", safety_response)
    workflow.add_node("out_of_scope_response", out_of_scope_response)
    workflow.add_node("econ_calculator", econ_calculator)
    workflow.add_node("fred_lookup", fred_lookup)
    workflow.add_node("retrieve_econ_docs", retrieve_econ_docs)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("world_bank_lookup", world_bank_lookup)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("validate_answer", validate_answer)

    workflow.add_edge(START, "validate_question")

    workflow.add_conditional_edges(
        "validate_question",
        _valid_question_route,
        {"valid": "classify_question", "invalid": END},
    )

    # Unsafe predictions/policy recommendations and off-topic questions are
    # both stopped before any retrieval. A question that names a supported
    # calculation and gives numbers skips retrieval and goes straight to the
    # calculator, since the answer is self-contained. A FRED-flavored
    # question skips retrieval too and goes straight to the FRED tool, same
    # as the calculator, before any local RAG. Everything else goes through
    # local document retrieval.
    workflow.add_conditional_edges(
        "classify_question",
        _classify_route,
        {
            "unsafe": "safety_response",
            "unknown": "out_of_scope_response",
            "calculate": "econ_calculator",
            "fred": "fred_lookup",
            "continue": "retrieve_econ_docs",
        },
    )
    workflow.add_edge("safety_response", END)
    workflow.add_edge("out_of_scope_response", END)

    workflow.add_edge("econ_calculator", "generate_answer")
    workflow.add_edge("fred_lookup", "generate_answer")
    workflow.add_edge("retrieve_econ_docs", "grade_documents")

    # country_comparison and time_series questions also call the World Bank
    # tool for a live number, on top of the retrieved local context.
    workflow.add_conditional_edges(
        "grade_documents",
        _needs_world_bank_route,
        {"lookup": "world_bank_lookup", "generate": "generate_answer"},
    )
    workflow.add_edge("world_bank_lookup", "generate_answer")

    workflow.add_edge("generate_answer", "validate_answer")
    workflow.add_edge("validate_answer", END)

    return workflow.compile()
