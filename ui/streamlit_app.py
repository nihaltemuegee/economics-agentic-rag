"""Streamlit UI for the Economics Agentic RAG assistant.

Calls the same compiled graph the FastAPI endpoint uses
(`src.graph.graph.build_graph`, see `src/api/app.py`) directly, so the agent
logic lives in exactly one place. If that import fails for any reason (e.g.
this script is somehow run in an environment where `src` isn't importable),
it falls back to calling the FastAPI server's `/ask` endpoint over HTTP —
run that separately with `uvicorn app.main:app --reload`.

Run with:
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

EXAMPLE_QUESTIONS = [
    "How do central bank rate hikes cool down price growth?",
    "Show GDP growth for Germany from 2018 to 2023.",
    "Compare inflation in Turkey and Germany from 2019 to 2023.",
    "What is unemployment?",
    "Should I invest based on next year’s inflation?",
]


@st.cache_resource(show_spinner=False)
def load_graph():
    from src.graph.graph import build_graph

    return build_graph()


@st.cache_resource(show_spinner=False)
def load_settings():
    from src.config import get_settings

    return get_settings()


try:
    GRAPH = load_graph()
    GRAPH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    GRAPH = None
    GRAPH_IMPORT_ERROR = str(exc)

try:
    SETTINGS = load_settings()
except Exception:  # pragma: no cover - environment-dependent
    SETTINGS = None


def run_agent(question: str) -> dict:
    """Run the agent on a question and return its result as a plain dict.

    Prefers calling the compiled graph directly (same object the FastAPI
    endpoint builds and invokes). Falls back to the local FastAPI server if
    the graph couldn't be built in this environment.
    """
    if GRAPH is not None:
        result = dict(GRAPH.invoke({"question": question}))
        result.pop("documents", None)  # not JSON-serializable, evidence has the same data
        return result

    response = requests.post(f"{API_BASE_URL}/ask", json={"question": question}, timeout=30)
    response.raise_for_status()
    return response.json()


def describe_safety_status(result: dict) -> tuple[str, str]:
    blocked = result.get("blocked")
    if blocked is None:
        blocked = result.get("query_type") in ("unsafe_prediction", "unknown")
    status = "Blocked" if blocked else "Allowed"
    detail_list = result.get("answer_status") or result.get("question_status") or []
    return status, "; ".join(detail_list)


def render_result(question: str, result: dict) -> None:
    st.subheader("Answer")
    st.write(result.get("answer", "No answer generated."))

    safety_status, safety_detail = describe_safety_status(result)
    col1, col2, col3 = st.columns(3)
    col1.metric("Query type", result.get("query_type") or "—")
    col2.metric("Safety status", safety_status)
    col3.metric("Retrieval backend", SETTINGS.vector_backend if SETTINGS else "—")
    if safety_detail:
        st.caption(safety_detail)

    evidence = result.get("evidence") or []
    if evidence:
        st.subheader("Evidence / source documents")
        st.dataframe(evidence, use_container_width=True)

    data_result = result.get("data_result")
    if data_result is not None:
        st.subheader("Data result")
        if isinstance(data_result, dict) and data_result.get("error"):
            st.error(data_result["error"])
        elif isinstance(data_result, dict):
            st.json(data_result)
        else:
            st.write(data_result)

    chart = result.get("chart")
    if chart:
        st.subheader(chart.get("title") or "Chart")
        import pandas as pd

        series = pd.DataFrame({chart.get("y_label") or "value": chart["y"]}, index=chart["x"])
        st.line_chart(series)
        if chart.get("source"):
            st.caption(f"Source: {chart['source']}")

    with st.expander("Raw JSON response"):
        st.json(result)


st.set_page_config(page_title="Economics Agentic RAG", page_icon="\U0001F4CA", layout="wide")

with st.sidebar:
    st.header("Example questions")
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if st.button(example, key=f"example_{i}", use_container_width=True):
            st.session_state["question_input"] = example

    st.header("Environment settings")
    if SETTINGS is not None:
        st.markdown(f"**VECTOR_BACKEND**: `{SETTINGS.vector_backend}`")
        st.markdown(f"**EMBEDDING_PROVIDER**: `{SETTINGS.embedding_provider}`")
    else:
        st.caption("Could not read settings — check your .env file.")
    st.caption(
        "- `VECTOR_BACKEND`: `keyword` (default, no key needed), `chroma` "
        "(local, on-disk vector search), or `pinecone` (cloud vector search).\n"
        "- `EMBEDDING_PROVIDER`: `local` (free, runs on your machine) or "
        "`openai` (costs API credits). Only used when `VECTOR_BACKEND` is "
        "`chroma` or `pinecone`."
    )
    if GRAPH_IMPORT_ERROR:
        st.caption(f"Using FastAPI fallback at {API_BASE_URL} ({GRAPH_IMPORT_ERROR})")

st.title("Economics Agentic RAG")
st.caption(
    "An educational demo, not financial, investment, or policy advice. "
    "Ask a beginner economics question below."
)

st.session_state.setdefault("question_input", "")
question = st.text_area("Your question", key="question_input", height=100)
ask_clicked = st.button("Ask", type="primary")

if ask_clicked and question.strip():
    with st.spinner("Thinking..."):
        try:
            result = run_agent(question)
        except Exception as exc:
            st.error(f"The agent could not answer that question: {exc}")
        else:
            st.session_state["last_question"] = question
            st.session_state["last_result"] = result

if "last_result" in st.session_state:
    render_result(st.session_state["last_question"], st.session_state["last_result"])
