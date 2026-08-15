from __future__ import annotations

import os
import re
from typing import Any

import requests

from src.prompts import (
    ECONOMICS_ANSWER_PROMPT,
    INVESTMENT_ADVICE_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    UNSAFE_PREDICTION_RESPONSE,
)
from src.rag.retrieval_router import retrieve_documents
from src.rag.retriever import Document
from src.tools import fred, world_bank
from src.tools.chart_utils import build_line_chart_payload
from src.tools.economic_math import (
    inflation_rate_from_cpi,
    percent_change,
    real_growth_rate,
    unemployment_rate_change,
    year_over_year_growth,
)

ECON_KEYWORDS = {
    "gdp", "inflation", "unemployment", "interest rate", "monetary policy",
    "fiscal policy", "recession", "supply", "demand", "trade", "tariff",
    "currency", "exchange rate", "central bank", "federal reserve", "economy",
    "economic", "market", "price", "wage", "tax", "deficit", "debt", "growth",
    "consumer", "producer", "labor", "capital", "purchasing power",
    "cpi", "federal funds", "fred",
}

# Forecasts and policy-recommendation requests: the local knowledge base can't
# ground an answer like that, so the assistant would just be guessing.
UNSAFE_PREDICTION_TERMS = {
    "will inflation", "will gdp", "will unemployment", "will the economy",
    "will there be a recession", "will the stock market", "will prices",
    "going to crash", "crash next", "predict", "forecast", "what will happen",
    "should the fed", "should the federal reserve", "should congress",
    "should the government", "recommend a policy", "best policy",
    "what policy should", "should interest rates be", "should rates be",
    "next year's inflation", "future inflation rate", "next year's gdp",
}

# Requests for a personalized investment action (as opposed to a forecast or
# policy opinion above) — checked separately so safety_response() can give a
# more specific "I can't give investment advice" message.
INVESTMENT_ADVICE_TERMS = {
    "should i invest", "should i buy", "should i sell", "should i hold", "should i trade",
}

# Descriptive/explanatory policy questions (answerable from local docs), as
# opposed to a forecast or a "should X do Y" recommendation request above.
POLICY_QUESTION_TERMS = {
    "monetary policy", "fiscal policy", "central bank", "federal reserve",
    "government spending", "tax policy",
}

COUNTRY_NAMES = {
    "united states", "united kingdom", "germany", "turkey", "italy", "spain",
    "japan", "china", "india", "france", "brazil", "canada", "australia",
    "mexico", "south africa",
}
COMPARISON_TERMS = {"compare", " vs ", " versus ", "compared to", "difference between", "which country"}

TIME_SERIES_TERMS = {
    "over time", "over the past", "trend", "historical", "history of",
    "since 19", "since 20", "year over year", "past decade", "past 5 years",
    "past 10 years", "time series", "how has", "growth over",
}

# Imperative verbs that signal the user wants a specific data point pulled up,
# not a conceptual explanation — e.g. "Get GDP growth for Germany" rather than
# "What is GDP growth?".
DATA_QUERY_VERBS = {"get", "show", "give me", "find", "fetch", "look up", "pull up"}

# FRED-native series phrasing. Unlike World Bank's country-specific figures,
# FRED series are US-specific, so these only signal "use FRED" when no other
# country is named (see classify_question) — otherwise a bare "inflation" or
# "gdp" alongside a country name should go through World Bank instead.
FRED_SERIES_TERMS = {
    "unemployment", "federal funds", "cpi", "consumer price index",
    "interest rate", "inflation", "gdp",
}

# Phrases that signal one of the economic_math.py calculator functions applies.
# Calculation-need is independent of query_type — e.g. a time_series question
# can still ask for a specific number crunched from the figures it gives.
CALCULATION_TERMS = {
    "real growth rate", "real gdp growth",
    "unemployment rate change", "change in unemployment",
    "inflation rate", "cpi",
    "year over year", "year-over-year", "yoy",
    "percent change", "percentage change",
}


_SMART_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"'}


def _normalize_quotes(text: str) -> str:
    """Replace curly quotes with their straight-quote equivalents.

    Typed or pasted text (e.g. "next year's inflation") often uses a curly
    apostrophe (U+2019) rather than a plain one, which would otherwise silently
    fail to match keyword phrases like "next year's inflation" below.
    """
    for smart, plain in _SMART_QUOTES.items():
        text = text.replace(smart, plain)
    return text


def _extract_numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _detect_year_range(question: str) -> tuple[int | None, int | None]:
    """Find a year range like "from 2018 to 2023" — or any two 4-digit years — in the question."""
    years = sorted(int(year) for year in re.findall(r"(?:19|20)\d{2}", question))
    if len(years) >= 2:
        return years[0], years[-1]
    return None, None


def looks_like_calculation(question: str) -> bool:
    """True if the question names a supported calculation and gives at least two numbers."""
    question = question.lower()
    return any(term in question for term in CALCULATION_TERMS) and len(_extract_numbers(question)) >= 2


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


def classify_question(state: dict[str, Any]) -> dict[str, Any]:
    """Classify the question into one of seven types using simple keyword rules.

    Order matters: a personalized investment-advice request ("should I
    invest/buy/sell/hold/trade") is caught first, then any other unsafe
    prediction/policy-recommendation request, both regardless of topic. An
    explicit "FRED" mention is checked
    next, before the ECON_KEYWORDS gate, since a question like "Get US CPI
    from FRED" doesn't literally contain any of those keywords. Then
    out-of-scope questions, then the more specific in-scope categories, with
    concept_explanation as the default for any remaining in-scope question.
    """
    question = _normalize_quotes(state["question"]).lower()

    if any(term in question for term in INVESTMENT_ADVICE_TERMS):
        return {"query_type": "unsafe_prediction", "blocked": True, "unsafe_reason": "investment_advice"}

    if any(term in question for term in UNSAFE_PREDICTION_TERMS):
        return {"query_type": "unsafe_prediction", "blocked": True, "unsafe_reason": "prediction_or_policy"}

    if "fred" in question:
        return {"query_type": "fred_time_series", "blocked": False}

    if not any(keyword in question for keyword in ECON_KEYWORDS):
        return {"query_type": "unknown", "blocked": True}

    if any(term in question for term in POLICY_QUESTION_TERMS):
        return {"query_type": "policy_question", "blocked": False}

    country_hits = sum(1 for name in COUNTRY_NAMES if name in question)
    has_data_query_verb = any(term in question for term in DATA_QUERY_VERBS)

    # A FRED-native series phrase (unemployment, CPI, federal funds rate, ...)
    # alongside a data-request verb, with no other country named, means the
    # US-specific FRED series — not a World Bank country lookup.
    if (
        any(term in question for term in FRED_SERIES_TERMS)
        and has_data_query_verb
        and country_hits == 0
    ):
        return {"query_type": "fred_time_series", "blocked": False}

    if country_hits >= 2 or any(term in question for term in COMPARISON_TERMS):
        return {"query_type": "country_comparison", "blocked": False}

    # A single country named alongside a data-request signal — an imperative
    # verb ("get"/"show"/...) or an explicit year range ("from 2018 to
    # 2023") — is a request for a specific figure, not a conceptual
    # question, even without one of the TIME_SERIES_TERMS phrases.
    has_year_range = _detect_year_range(question) != (None, None)
    if any(term in question for term in TIME_SERIES_TERMS) or has_year_range or (
        country_hits >= 1 and has_data_query_verb
    ):
        return {"query_type": "time_series", "blocked": False}

    return {"query_type": "concept_explanation", "blocked": False}


def safety_response(state: dict[str, Any]) -> dict[str, Any]:
    if state.get("unsafe_reason") == "investment_advice":
        return {
            "answer": INVESTMENT_ADVICE_RESPONSE,
            "answer_valid": True,
            "answer_status": ["Blocked: personalized investment advice or prediction request."],
        }
    return {
        "answer": UNSAFE_PREDICTION_RESPONSE,
        "answer_valid": True,
        "answer_status": ["Blocked: unsafe prediction or policy-recommendation request."],
    }


def out_of_scope_response(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": OUT_OF_SCOPE_RESPONSE,
        "answer_valid": True,
        "answer_status": ["Blocked: question is not economics-related."],
    }


def econ_calculator(state: dict[str, Any]) -> dict[str, Any]:
    """Run the matching economic_math.py function against the numbers in the question.

    Checked most-specific phrase first, so a question that could loosely match
    more than one calculator (e.g. mentioning both "inflation rate" and
    "year over year") still gets the more precise formula.
    """
    question = state["question"].lower()
    numbers = _extract_numbers(question)

    # A question can reach this node with query_type "unknown" if it names a
    # calculation but happens to use no ECON_KEYWORDS (e.g. "percent change
    # from 100 to 120"). It's clearly in-scope once it's here, so correct that.
    update: dict[str, Any] = {"needs_calculation": True}
    if state.get("query_type") == "unknown":
        update["query_type"] = "concept_explanation"
        update["blocked"] = False

    try:
        if ("real growth rate" in question or "real gdp growth" in question) and len(numbers) >= 2:
            nominal_growth, inflation_rate = numbers[0], numbers[1]
            result = real_growth_rate(nominal_growth, inflation_rate)
            update["calculation_result"] = (
                f"Real growth rate = Nominal growth - Inflation rate "
                f"= {nominal_growth}% - {inflation_rate}% = {result:.2f}%"
            )
        elif ("unemployment rate change" in question or "change in unemployment" in question) and len(numbers) >= 2:
            previous_rate, current_rate = numbers[0], numbers[1]
            result = unemployment_rate_change(previous_rate, current_rate)
            update["calculation_result"] = (
                f"Unemployment rate change = Current rate - Previous rate "
                f"= {current_rate}% - {previous_rate}% = {result:.2f} percentage points"
            )
        elif ("inflation rate" in question or "cpi" in question) and len(numbers) >= 2:
            previous_cpi, current_cpi = numbers[0], numbers[1]
            result = inflation_rate_from_cpi(previous_cpi, current_cpi)
            update["calculation_result"] = (
                f"Inflation rate = (Current CPI - Previous CPI) / Previous CPI x 100 "
                f"= ({current_cpi} - {previous_cpi}) / {previous_cpi} x 100 = {result:.2f}%"
            )
        elif ("year over year" in question or "year-over-year" in question or "yoy" in question) and len(numbers) >= 2:
            previous_year, current_year = numbers[0], numbers[1]
            result = year_over_year_growth(previous_year, current_year)
            update["calculation_result"] = (
                f"Year-over-year growth = ({current_year} - {previous_year}) / {previous_year} x 100 "
                f"= {result:.2f}%"
            )
        elif ("percent change" in question or "percentage change" in question) and len(numbers) >= 2:
            old_value, new_value = numbers[0], numbers[1]
            result = percent_change(old_value, new_value)
            update["calculation_result"] = (
                f"Percent change = ({new_value} - {old_value}) / {old_value} x 100 = {result:.2f}%"
            )
        else:
            update["calculation_result"] = "Not enough information in the question to complete this calculation."
    except ValueError as exc:
        update["calculation_result"] = f"Calculation could not be completed: {exc}"

    return update


def _detect_indicator(question: str) -> tuple[str, str]:
    """Pick a World Bank indicator code from the question. Checked most-specific first."""
    if "gdp" in question and "grow" in question:
        # Catches "gdp growth", "GDP grown", "GDP growing", etc.
        return world_bank.GDP_GROWTH, "GDP growth (annual %)"
    if "unemployment" in question:
        return world_bank.UNEMPLOYMENT, "Unemployment, total (% of labor force)"
    if "inflation" in question:
        return world_bank.INFLATION, "Inflation, consumer prices (annual %)"
    if "gdp" in question:
        return world_bank.GDP_CURRENT_USD, "GDP (current US$)"
    return world_bank.INFLATION, "Inflation, consumer prices (annual %)"


def _format_indicator_value(indicator_code: str, value: float) -> str:
    if indicator_code == world_bank.GDP_CURRENT_USD:
        return f"${value:,.0f}"
    return f"{value:.2f}%"


def world_bank_lookup(state: dict[str, Any]) -> dict[str, Any]:
    """Look up a World Bank indicator for the country/countries named in the question.

    Used for country_comparison and time_series questions. Defaults to the
    United States if no country is named, and to the single most recent
    published value if no year range is named. Looks up at most two
    countries, since that's all a "compare X and Y" question needs.

    Only builds a chart when exactly one country was looked up and it has a
    real multi-point series — a single line chart can't fairly represent a
    two-country comparison, and a single most-recent value isn't a series.
    """
    question = state["question"].lower()
    indicator_code, indicator_label = _detect_indicator(question)
    start_year, end_year = _detect_year_range(question)

    country_names = [name for name in COUNTRY_NAMES if name in question] or ["united states"]
    countries_to_look_up = country_names[:2]

    summaries = []
    chart = None
    for name in countries_to_look_up:
        country_code = world_bank.resolve_country_code(name)
        result = world_bank.fetch_world_bank_indicator(country_code, indicator_code, start_year, end_year)

        if "error" in result:
            summaries.append(f"{name.title()}: {result['error']}")
            continue

        points = result["data"]
        if len(points) == 1:
            point = points[0]
            summaries.append(
                f"{result['country']}: {indicator_label} in {point['year']} was "
                f"{_format_indicator_value(indicator_code, point['value'])}"
            )
        else:
            series = ", ".join(
                f"{point['year']}: {_format_indicator_value(indicator_code, point['value'])}" for point in points
            )
            summaries.append(f"{result['country']}: {indicator_label} — {series}")

            if len(countries_to_look_up) == 1:
                chart = build_line_chart_payload(
                    title=f"{indicator_label} — {result['country']}",
                    x_values=[point["year"] for point in points],
                    y_values=[point["value"] for point in points],
                    y_label=indicator_label,
                    source="World Bank Open Data",
                )

    return {
        "data_result": " | ".join(summaries) + " (source: World Bank Open Data)",
        "chart": chart,
    }


def _detect_fred_series(question: str) -> str:
    """Pick a FRED series ID from the question. Checked most-specific first."""
    if "federal funds" in question:
        return fred.FEDFUNDS
    if "consumer price index" in question or "cpi" in question:
        return fred.CPIAUCSL
    if "unemployment" in question:
        return fred.UNRATE
    if "gdp" in question:
        return fred.GDP
    if "interest rate" in question:
        return fred.FEDFUNDS
    return fred.UNRATE


def fred_lookup(state: dict[str, Any]) -> dict[str, Any]:
    """Look up a FRED series named or implied by the question.

    Triggered when the question mentions FRED, or is classified as
    fred_time_series. Always returns a structured data_result — including a
    clear error dict if FRED_API_KEY isn't set — instead of silently
    falling back to local RAG. Only builds a chart when data actually came
    back (chart stays None on any error, including a missing API key) and
    there are at least two observations to plot.
    """
    question = state["question"].lower()
    series_id = _detect_fred_series(question)
    start_year, end_year = _detect_year_range(question)
    start_date = f"{start_year}-01-01" if start_year else None
    end_date = f"{end_year}-12-31" if end_year else None

    update: dict[str, Any] = {"chart": None}
    if state.get("query_type") != "fred_time_series":
        update["query_type"] = "fred_time_series"
        update["blocked"] = False

    result = fred.fetch_fred_series(series_id, start_date=start_date, end_date=end_date)

    if "error" in result:
        update["data_result"] = {"source": "FRED", "error": result["error"], "series_id": series_id}
    else:
        observations = result["observations"]
        update["data_result"] = {
            "source": "FRED",
            "series_id": series_id,
            "observations": observations,
        }
        if len(observations) >= 2:
            update["chart"] = build_line_chart_payload(
                title=f"{series_id} (FRED)",
                x_values=[point["date"] for point in observations],
                y_values=[point["value"] for point in observations],
                y_label=series_id,
                source="FRED",
            )

    return update


def retrieve_econ_docs(state: dict[str, Any]) -> dict[str, Any]:
    """Retrieve relevant chunks via the retrieval router (src/rag/retrieval_router.py),
    whichever VECTOR_BACKEND is configured.

    The router returns flat {"source", "chunk", "preview", "score"} dicts,
    used directly as evidence. `documents` are lightweight Document objects
    rebuilt from that same data (content = preview) so grade_documents() and
    generate_answer() below can keep working unchanged, without needing to
    know which backend actually answered the query.
    """
    results = retrieve_documents(state["question"])
    documents = [
        Document(
            page_content=result["preview"],
            metadata={"source": result["source"], "chunk": result["chunk"], "score": result["score"]},
        )
        for result in results
    ]
    return {"documents": documents, "evidence": results}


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
            "score": doc.metadata.get("score"),
        }
        for doc in graded_docs
    ]
    return {"documents": graded_docs, "evidence": evidence}


def _format_context(docs: list[Any]) -> str:
    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[Source {index}: {source}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def _format_data_result_for_answer(data_result: Any) -> str:
    """Render data_result as readable text — it may be a World Bank string or a FRED dict."""
    if not isinstance(data_result, dict):
        return str(data_result)

    if "error" in data_result:
        return f"{data_result.get('source', 'Live data')} error: {data_result['error']} (series: {data_result.get('series_id', 'unknown')})"

    observations = data_result.get("observations", [])
    series_id = data_result.get("series_id", "")
    if len(observations) == 1:
        point = observations[0]
        series_text = f"{point['date']}: {point['value']}"
    else:
        preview = observations[-5:]
        series_text = ", ".join(f"{point['date']}: {point['value']}" for point in preview)
    return f"{series_id} (source: FRED) — {series_text}"


# The exact placeholder value shipped in .env.example — if this is still in
# place, the key was never actually configured. Same convention as
# src/tools/fred.py's PLACEHOLDER_API_KEY.
PLACEHOLDER_GROQ_API_KEY = "your_groq_api_key_here"


def _call_groq(prompt: str, model: str, api_key: str | None) -> str:
    """Call Groq's free-tier, OpenAI-compatible chat API and return the response text.

    No local compute needed (unlike LLM_PROVIDER=local/Ollama), so this works
    on any machine, including ones too old to run Ollama. Get a free key at
    https://console.groq.com/keys — no credit card required for the free
    tier. Raises ValueError if GROQ_API_KEY is missing or still the
    .env.example placeholder, and on any other failure (network error, bad
    response shape); the caller is responsible for falling back gracefully.
    """
    if not api_key or api_key.strip() == PLACEHOLDER_GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not configured. Add a real key to your .env file.")

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"Unexpected Groq response shape: {payload}") from exc


def _call_ollama(prompt: str, model: str, base_url: str) -> str:
    """Call a local Ollama model and return its response text.

    Requires Ollama (https://ollama.com) installed and running locally, with
    `model` already pulled (e.g. `ollama pull llama3.2`). No API key, no
    per-call cost, no quota limits — everything runs on this machine. Raises
    on any failure (connection refused, model not pulled, bad response
    shape); the caller is responsible for falling back gracefully.
    """
    response = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if "response" not in payload:
        raise ValueError(f"Unexpected Ollama response shape: {payload}")
    return payload["response"]


def generate_answer(state: dict[str, Any]) -> dict[str, Any]:
    docs = state.get("documents", [])
    context = _format_context(docs)
    calculation_result = state.get("calculation_result")
    data_result = state.get("data_result")
    data_result_text = _format_data_result_for_answer(data_result) if data_result else None

    from src.config import get_settings

    settings = get_settings()
    prompt = ECONOMICS_ANSWER_PROMPT.format(
        question=state["question"],
        context=context or "None",
        data_result=data_result_text or "None",
        calculation_result=calculation_result or "None",
    )

    if settings.llm_provider == "local":
        try:
            answer_text = _call_ollama(prompt, settings.ollama_model, settings.ollama_base_url)
            return {"answer": answer_text}
        except Exception as exc:
            fallback_note = f"Local LLM (Ollama) call failed, using fallback response. Error: {exc}"
    elif settings.llm_provider == "groq":
        try:
            answer_text = _call_groq(prompt, settings.groq_model, settings.groq_api_key)
            return {"answer": answer_text}
        except Exception as exc:
            fallback_note = f"Groq call failed, using fallback response. Error: {exc}"
    elif os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=settings.openai_model, temperature=0)
            response = llm.invoke(prompt)
            return {"answer": response.content}
        except Exception as exc:
            fallback_note = f"LLM generation failed, using fallback response. Error: {exc}"
    else:
        fallback_note = "OPENAI_API_KEY not set, using fallback response."

    if calculation_result:
        answer = f"Calculation: {calculation_result}\n\nNote: {fallback_note}"
        return {"answer": answer}

    if data_result_text and not context:
        # A FRED-only (or World-Bank-only) answer with no local retrieval to ground it.
        answer = f"Live data: {data_result_text}\n\nNote: {fallback_note}"
        return {"answer": answer}

    source_names = sorted({doc.metadata.get("source", "unknown") for doc in docs})
    source_text = ", ".join(source_names) if source_names else "the local knowledge base"

    answer = f"Based on {source_text}, here is the most relevant information:\n\n{context[:1600]}\n\n"
    if data_result_text:
        answer += f"Live data: {data_result_text}\n\n"
    answer += f"Note: {fallback_note}"
    return {"answer": answer}


def validate_answer(state: dict[str, Any]) -> dict[str, Any]:
    answer = state.get("answer", "")
    if not answer.strip():
        return {"answer_valid": False, "answer_status": ["Empty answer."]}
    return {"answer_valid": True, "answer_status": ["Answer passed validation."]}
