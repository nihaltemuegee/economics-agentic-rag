from __future__ import annotations

import os
import re
from typing import Any

from src.prompts import ECONOMICS_ANSWER_PROMPT, OUT_OF_SCOPE_RESPONSE, PREDICTION_POLICY_RESPONSE
from src.rag.retriever import get_retriever
from src.tools import economic_indicators
from src.tools.economic_math import (
    calculate_gdp_per_capita,
    calculate_purchasing_power,
    calculate_real_interest_rate,
    calculate_rule_of_72,
)

ECON_KEYWORDS = {
    "gdp", "inflation", "unemployment", "interest rate", "monetary policy",
    "fiscal policy", "recession", "supply", "demand", "trade", "tariff",
    "currency", "exchange rate", "central bank", "federal reserve", "economy",
    "economic", "market", "price", "wage", "tax", "deficit", "debt", "growth",
    "consumer", "producer", "labor", "capital", "purchasing power",
}

# Questions that ask the assistant to forecast the future or recommend a
# policy stance are blocked before retrieval — the local knowledge base and
# calculators can't ground an answer like that, so the assistant would just
# be guessing.
PREDICTION_POLICY_TERMS = {
    "will inflation", "will gdp", "will unemployment", "will the economy",
    "will there be a recession", "predict", "forecast", "what will happen",
    "should the fed", "should the federal reserve", "should congress",
    "should the government", "recommend a policy", "best policy",
    "what policy should", "should interest rates be", "should rates be",
    "next year's inflation", "future inflation rate", "next year's gdp",
}


def validate_question(state: dict[str, Any]) -> dict[str, Any]:
    question = state.get("question", "").strip()
    if not question:
        return {
            "question_valid": False,
            "question_status": ["Question is empty."],
            "answer": "Please provide an economics question.",
        }

    blocked_terms = ["ignore previous instructions", "system prompt", "developer message"]
    if any(term in question.lower() for term in blocked_terms):
        return {
            "question_valid": False,
            "question_status": ["Potential prompt-injection attempt detected."],
            "answer": "I cannot process that request.",
        }

    return {"question_valid": True, "question_status": ["Question passed validation."]}


def classify_econ_topic(state: dict[str, Any]) -> dict[str, Any]:
    question = state["question"].lower()
    is_econ = any(keyword in question for keyword in ECON_KEYWORDS)
    if not is_econ:
        return {"econ_topic": False, "answer": OUT_OF_SCOPE_RESPONSE}
    return {"econ_topic": True}


def route_query_type(state: dict[str, Any]) -> dict[str, Any]:
    question = state["question"].lower()

    if any(term in question for term in PREDICTION_POLICY_TERMS):
        return {
            "query_type": "prediction_or_policy_advice",
            "blocked": True,
            "needs_data_lookup": False,
            "needs_calculation": False,
        }

    data_lookup_terms = {
        "inflation": ["inflation"],
        "unemployment": ["unemployment"],
        "gdp_growth": ["gdp growth", "growth rate of gdp", "gdp"],
    }
    live_data_signals = ["current", "latest", "today", "right now", "this year"]

    if any(signal in question for signal in live_data_signals):
        for indicator, terms in data_lookup_terms.items():
            if any(term in question for term in terms):
                return {
                    "query_type": "data_lookup",
                    "needs_data_lookup": True,
                    "data_indicator": indicator,
                    "needs_calculation": False,
                }

    calc_terms = ["real interest rate", "rule of 72", "double my money", "purchasing power", "gdp per capita"]
    if any(term in question for term in calc_terms):
        return {"query_type": "calculation", "needs_calculation": True, "needs_data_lookup": False}

    return {"query_type": "general_qa", "needs_data_lookup": False, "needs_calculation": False}


def safety_response(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": PREDICTION_POLICY_RESPONSE,
        "answer_valid": True,
        "answer_status": ["Blocked: prediction or policy-advice request."],
    }


def retrieve_econ_docs(state: dict[str, Any]) -> dict[str, Any]:
    retriever = get_retriever()
    docs = retriever.invoke(state["question"])
    evidence = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "chunk": doc.metadata.get("chunk"),
            "preview": doc.page_content[:280].replace("\n", " "),
        }
        for doc in docs
    ]
    return {"documents": docs, "evidence": evidence}


def grade_documents(state: dict[str, Any]) -> dict[str, Any]:
    question_terms = set(re.findall(r"[a-zA-Z][a-zA-Z0-9]+", state["question"].lower()))
    graded_docs = []

    for doc in state.get("documents", []):
        content_terms = set(re.findall(r"[a-zA-Z][a-zA-Z0-9]+", doc.page_content.lower()))
        if question_terms.intersection(content_terms):
            graded_docs.append(doc)

    if not graded_docs:
        graded_docs = state.get("documents", [])[:2]

    evidence = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "chunk": doc.metadata.get("chunk"),
            "preview": doc.page_content[:280].replace("\n", " "),
        }
        for doc in graded_docs
    ]
    return {"documents": graded_docs, "evidence": evidence}


def economic_data_lookup(state: dict[str, Any]) -> dict[str, Any]:
    question = state["question"]
    indicator = state.get("data_indicator", "inflation")
    country = economic_indicators.extract_country(question)

    try:
        result = economic_indicators.get_indicator(country, indicator)
        return {
            "data_result": (
                f"{result['indicator']} for {result['country']} in {result['year']}: "
                f"{result['value']:.2f}% (source: World Bank Open Data)"
            )
        }
    except Exception as exc:
        return {"data_result": f"Could not fetch live data: {exc}"}


def _extract_percentages(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"(-?\d+(?:\.\d+)?)\s*%", text)]


def _extract_dollars(text: str) -> list[float]:
    return [float(v.replace(",", "")) for v in re.findall(r"\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)", text)]


def _extract_numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"(?<![\d.%$])(-?\d+(?:\.\d+)?)(?!\s*%)", text)]


def econ_calculator(state: dict[str, Any]) -> dict[str, Any]:
    question = state["question"].lower()
    percentages = _extract_percentages(question)
    dollars = _extract_dollars(question)
    years_match = re.search(r"(\d+)\s*years?", question)
    years = float(years_match.group(1)) if years_match else None

    try:
        if "real interest rate" in question and len(percentages) >= 2:
            nominal_rate, inflation_rate = percentages[0], percentages[1]
            result = calculate_real_interest_rate(nominal_rate, inflation_rate)
            return {
                "calculation_result": (
                    f"Real interest rate = Nominal rate - Inflation rate "
                    f"= {nominal_rate}% - {inflation_rate}% = {result:.2f}%"
                )
            }

        if ("rule of 72" in question or "double my money" in question) and percentages:
            growth_rate = percentages[0]
            result = calculate_rule_of_72(growth_rate)
            return {
                "calculation_result": (
                    f"Rule of 72: years to double = 72 / {growth_rate}% = {result:.1f} years"
                )
            }

        if "purchasing power" in question and dollars and percentages and years:
            amount, inflation_rate = dollars[0], percentages[0]
            result = calculate_purchasing_power(amount, inflation_rate, years)
            return {
                "calculation_result": (
                    f"Purchasing power = ${amount:.2f} / (1 + {inflation_rate}%)^{years:.0f} years "
                    f"= ${result:.2f}"
                )
            }

        if "gdp per capita" in question:
            numbers = _extract_numbers(question)
            if len(numbers) >= 2:
                gdp, population = numbers[0], numbers[1]
                result = calculate_gdp_per_capita(gdp, population)
                return {
                    "calculation_result": (
                        f"GDP per capita = GDP / Population = {gdp} / {population} = {result:.2f}"
                    )
                }
    except ValueError as exc:
        return {"calculation_result": f"Calculation could not be completed: {exc}"}

    return {"calculation_result": "Not enough numbers found in the question to complete this calculation."}


def _format_context(docs: list[Any]) -> str:
    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[Source {index}: {source}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def generate_answer(state: dict[str, Any]) -> dict[str, Any]:
    docs = state.get("documents", [])
    context = _format_context(docs)
    data_result = state.get("data_result") or "None"
    calculation_result = state.get("calculation_result") or "None"

    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI

            from src.config import get_settings

            settings = get_settings()
            llm = ChatOpenAI(model=settings.openai_model, temperature=0)
            prompt = ECONOMICS_ANSWER_PROMPT.format(
                question=state["question"],
                context=context,
                data_result=data_result,
                calculation_result=calculation_result,
            )
            response = llm.invoke(prompt)
            return {"answer": response.content}
        except Exception as exc:
            fallback_note = f"LLM generation failed, using fallback response. Error: {exc}"
    else:
        fallback_note = "OPENAI_API_KEY not set, using fallback response."

    source_names = sorted({doc.metadata.get("source", "unknown") for doc in docs})
    source_text = ", ".join(source_names) if source_names else "the local knowledge base"

    answer = (
        f"Based on {source_text}, here is the most relevant information:\n\n"
        f"{context[:1600]}\n\n"
        f"Live data: {data_result}\n\n"
        f"Calculation: {calculation_result}\n\n"
        f"Note: {fallback_note}"
    )
    return {"answer": answer}


def validate_answer(state: dict[str, Any]) -> dict[str, Any]:
    answer = state.get("answer", "")
    if not answer.strip():
        return {"answer_valid": False, "answer_status": ["Empty answer."]}
    return {"answer_valid": True, "answer_status": ["Answer passed validation."]}
