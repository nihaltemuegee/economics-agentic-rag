from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from src.graph.graph import build_graph

app = FastAPI(
    title="Economics Agentic RAG API",
    description="Agentic RAG assistant for beginner economics questions.",
    version="0.1.0",
)

graph = build_graph()


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    answer: str
    query_type: str | None = None
    evidence: list[dict] = []
    calculation_result: str | None = None
    data_result: Any = None
    chart: dict | None = None
    answer_valid: bool | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=QuestionResponse)
def ask(request: QuestionRequest) -> QuestionResponse:
    result = graph.invoke({"question": request.question})
    return QuestionResponse(
        question=request.question,
        answer=result.get("answer", "No answer generated."),
        query_type=result.get("query_type"),
        evidence=result.get("evidence", []),
        calculation_result=result.get("calculation_result"),
        data_result=result.get("data_result"),
        chart=result.get("chart"),
        answer_valid=result.get("answer_valid"),
    )
