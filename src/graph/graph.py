from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    classify_econ_topic,
    econ_calculator,
    economic_data_lookup,
    generate_answer,
    grade_documents,
    retrieve_econ_docs,
    route_query_type,
    validate_answer,
    validate_question,
)
from src.graph.state import EconomicsAgentState


def _valid_question_route(state: EconomicsAgentState) -> str:
    return "valid" if state.get("question_valid") else "invalid"


def _econ_topic_route(state: EconomicsAgentState) -> str:
    return "econ" if state.get("econ_topic") else "not_econ"


def _tool_route(state: EconomicsAgentState) -> str:
    if state.get("needs_data_lookup"):
        return "data_lookup"
    if state.get("needs_calculation"):
        return "calculate"
    return "generate"


def build_graph():
    workflow = StateGraph(EconomicsAgentState)

    workflow.add_node("validate_question", validate_question)
    workflow.add_node("classify_econ_topic", classify_econ_topic)
    workflow.add_node("route_query_type", route_query_type)
    workflow.add_node("retrieve_econ_docs", retrieve_econ_docs)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("economic_data_lookup", economic_data_lookup)
    workflow.add_node("econ_calculator", econ_calculator)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("validate_answer", validate_answer)

    workflow.add_edge(START, "validate_question")

    workflow.add_conditional_edges(
        "validate_question",
        _valid_question_route,
        {"valid": "classify_econ_topic", "invalid": END},
    )

    workflow.add_conditional_edges(
        "classify_econ_topic",
        _econ_topic_route,
        {"econ": "route_query_type", "not_econ": END},
    )

    # Local document retrieval always runs first, before any tool call.
    workflow.add_edge("route_query_type", "retrieve_econ_docs")
    workflow.add_edge("retrieve_econ_docs", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        _tool_route,
        {
            "data_lookup": "economic_data_lookup",
            "calculate": "econ_calculator",
            "generate": "generate_answer",
        },
    )

    workflow.add_edge("economic_data_lookup", "generate_answer")
    workflow.add_edge("econ_calculator", "generate_answer")
    workflow.add_edge("generate_answer", "validate_answer")
    workflow.add_edge("validate_answer", END)

    return workflow.compile()
