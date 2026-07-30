# API Examples

Every example below was captured from a real, running instance of this project
(`uvicorn app.main:app`), not hand-written — `answer` text is trimmed with `...` where long,
but everything else is verbatim. No `OPENAI_API_KEY` was set when these were captured, so
every `answer` ends with the template fallback note; with a key set, `answer` would instead
be the LLM's rephrasing of the same context/data. See [README.md](../README.md) for the
request/response schema and [project_summary.md](project_summary.md) for a plain-language
overview.

All requests are:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "..."}'
```

---

## Health check

```bash
curl http://127.0.0.1:8000/health
```

```json
{ "status": "ok" }
```

---

## Concept explanation (local RAG)

**Question:** `"What is inflation?"`

```json
{
  "question": "What is inflation?",
  "answer": "Based on fiscal_policy.md, inflation.md, unemployment.md, here is the most relevant information:\n\n[Source 1: inflation.md]\n## Causes of inflation\n\nDemand-pull inflation happens when demand for goods and services outpaces supply. ...\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "concept_explanation",
  "evidence": [
    { "source": "inflation.md", "chunk": 2, "preview": "## Causes of inflation  Demand-pull inflation happens when demand for goods and services outpaces supply. ..." },
    { "source": "inflation.md", "chunk": 0, "preview": "# Inflation  Inflation is the rate at which the general price level of goods and services rises over time, ..." },
    { "source": "unemployment.md", "chunk": 2, "preview": "## Natural rate of unemployment  The natural rate of unemployment is the level of unemployment that exists ..." },
    { "source": "unemployment.md", "chunk": 3, "preview": "## Unemployment and inflation  Economists have observed a historical relationship, called the Phillips curve, ..." },
    { "source": "fiscal_policy.md", "chunk": 0, "preview": "# Fiscal Policy  Fiscal policy refers to how a government uses spending and taxation to influence the economy. ..." }
  ],
  "calculation_result": null,
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

## Policy question (also local RAG)

**Question:** `"How does monetary policy affect interest rates?"`

Classified as `policy_question`, not `concept_explanation` — it's still answered from local
documents, but the classifier tracks it separately since it's *describing* a policy
mechanism rather than defining a term. Compare with the *refused* policy question below.

```json
{
  "question": "How does monetary policy affect interest rates?",
  "answer": "Based on interest_rates.md, monetary_policy.md, here is the most relevant information:\n\n[Source 1: monetary_policy.md]\n## Expansionary vs. contractionary policy\n\nExpansionary monetary policy lowers interest rates ...\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "policy_question",
  "evidence": [
    { "source": "monetary_policy.md", "chunk": 2, "preview": "## Expansionary vs. contractionary policy  Expansionary monetary policy lowers interest rates and increases the money supply ..." },
    { "source": "interest_rates.md", "chunk": 2, "preview": "## Central banks and interest rates  Central banks, such as the U.S. Federal Reserve, set short-term policy interest rates ..." },
    { "source": "interest_rates.md", "chunk": 3, "preview": "## Interest rates and asset prices  Interest rates affect the price of bonds, stocks, and real estate. ..." },
    { "source": "monetary_policy.md", "chunk": 0, "preview": "# Monetary Policy  Monetary policy refers to the actions a central bank takes to manage the money supply ..." },
    { "source": "monetary_policy.md", "chunk": 1, "preview": "## Tools of monetary policy  Central banks primarily use short-term policy interest rates, reserve requirements for banks, ..." }
  ],
  "calculation_result": null,
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

---

## Country comparison (World Bank, live)

**Question:** `"Compare inflation in the United States and Germany."`

Local documents *and* a live World Bank lookup both contribute. No `chart` — a single line
can't represent two countries (see [Charts](#chart-ready-time-series-world-bank-live) below for
the single-country case that does get one).

```json
{
  "question": "Compare inflation in the United States and Germany.",
  "answer": "Based on inflation.md, interest_rates.md, monetary_policy.md, here is the most relevant information:\n\n[Source 1: interest_rates.md]\n## Nominal vs. real interest rates\n\n...\n\nLive data: United States: Inflation, consumer prices (annual %) in 2024 was 2.95% | Germany: Inflation, consumer prices (annual %) in 2025 was 2.17% (source: World Bank Open Data)\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "country_comparison",
  "evidence": [
    { "source": "interest_rates.md", "chunk": 1, "preview": "## Nominal vs. real interest rates  The nominal interest rate is the stated rate before adjusting for inflation. ..." },
    { "source": "inflation.md", "chunk": 2, "preview": "## Causes of inflation  Demand-pull inflation happens when demand for goods and services outpaces supply. ..." },
    { "source": "interest_rates.md", "chunk": 2, "preview": "## Central banks and interest rates  Central banks, such as the U.S. Federal Reserve, set short-term policy interest rates ..." },
    { "source": "monetary_policy.md", "chunk": 2, "preview": "## Expansionary vs. contractionary policy  Expansionary monetary policy lowers interest rates ..." },
    { "source": "inflation.md", "chunk": 4, "preview": "## Deflation  Deflation is the opposite of inflation: a sustained decrease in the general price level. ..." }
  ],
  "calculation_result": null,
  "data_result": "United States: Inflation, consumer prices (annual %) in 2024 was 2.95% | Germany: Inflation, consumer prices (annual %) in 2025 was 2.17% (source: World Bank Open Data)",
  "chart": null,
  "answer_valid": true
}
```

## Chart-ready time series (World Bank, live)

**Question:** `"Get GDP growth for Germany from 2018 to 2020."`

A single country with an explicit year range gets both a `data_result` summary string and a
`chart` payload with the same numbers, ready to hand to a plotting library.

```json
{
  "question": "Get GDP growth for Germany from 2018 to 2020.",
  "answer": "Based on gdp_growth.md, inflation.md, interest_rates.md, here is the most relevant information:\n\n...\n\nLive data: Germany: GDP growth (annual %) — 2018: 1.14%, 2019: 0.98%, 2020: -4.13% (source: World Bank Open Data)\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "time_series",
  "evidence": [
    { "source": "gdp_growth.md", "chunk": 2, "preview": "## GDP growth rate  The GDP growth rate is the percentage change in real GDP from one period to the next. ..." },
    { "source": "gdp_growth.md", "chunk": 1, "preview": "## Nominal vs. real GDP  Nominal GDP is measured using current prices. ..." },
    { "source": "gdp_growth.md", "chunk": 3, "preview": "## GDP per capita  GDP per capita divides total GDP by the population. ..." },
    { "source": "inflation.md", "chunk": 2, "preview": "## Causes of inflation  Demand-pull inflation happens when demand for goods and services outpaces supply. ..." },
    { "source": "interest_rates.md", "chunk": 2, "preview": "## Central banks and interest rates  Central banks, such as the U.S. Federal Reserve, set short-term policy interest rates ..." }
  ],
  "calculation_result": null,
  "data_result": "Germany: GDP growth (annual %) — 2018: 1.14%, 2019: 0.98%, 2020: -4.13% (source: World Bank Open Data)",
  "chart": {
    "type": "line",
    "title": "GDP growth (annual %) — Germany",
    "x": ["2018", "2019", "2020"],
    "y": [1.1356960459984899, 0.977734697038784, -4.13191443239947],
    "y_label": "GDP growth (annual %)",
    "source": "World Bank Open Data"
  },
  "answer_valid": true
}
```

---

## FRED lookup, key not configured

**Question:** `"Get US unemployment rate from FRED."`

Captured with `FRED_API_KEY` left as the `.env.example` placeholder. The question is still
correctly classified and the FRED tool is still invoked — it just reports why it couldn't
return data, rather than silently falling back to local documents or crashing. With a real
key configured, `data_result` and `chart` would instead look like the World Bank example
above (with `"source": "FRED"` and `"series_id": "UNRATE"`), and `data_result.observations`
would hold the raw `{"date", "value"}` pairs.

```json
{
  "question": "Get US unemployment rate from FRED.",
  "answer": "Live data: FRED error: FRED_API_KEY is not configured. Add a real key to your .env file. (series: UNRATE)\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "fred_time_series",
  "evidence": [],
  "calculation_result": null,
  "data_result": {
    "source": "FRED",
    "error": "FRED_API_KEY is not configured. Add a real key to your .env file.",
    "series_id": "UNRATE"
  },
  "chart": null,
  "answer_valid": true
}
```

---

## Calculation

**Question:** `"What is the real growth rate if nominal growth is 6% and inflation is 2%?"`

Calculation questions skip retrieval entirely — the answer is self-contained, so `evidence`
is empty and `query_type` reflects whatever the classifier would have said regardless of the
calculation (here, `concept_explanation`, since the question itself has no country/FRED/
time-series signal).

```json
{
  "question": "What is the real growth rate if nominal growth is 6% and inflation is 2%?",
  "answer": "Calculation: Real growth rate = Nominal growth - Inflation rate = 6.0% - 2.0% = 4.00%\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "concept_explanation",
  "evidence": [],
  "calculation_result": "Real growth rate = Nominal growth - Inflation rate = 6.0% - 2.0% = 4.00%",
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

## Calculation — handled error (division by zero)

**Question:** `"What is the percent change from 0 to 50?"`

A percent change from zero is mathematically undefined. `economic_math.py` raises a
`ValueError` with a clear message instead of letting a raw `ZeroDivisionError` escape, and
the calculator node catches it — no 500 error, no crash, just an honest answer.

```json
{
  "question": "What is the percent change from 0 to 50?",
  "answer": "Calculation: Calculation could not be completed: Old value cannot be zero — percent change from zero is undefined.\n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "concept_explanation",
  "evidence": [],
  "calculation_result": "Calculation could not be completed: Old value cannot be zero — percent change from zero is undefined.",
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

---

## Refused: unsafe prediction / policy recommendation

**Question:** `"Will inflation go up next year?"`

Stopped before any retrieval or tool call — no document search, no live data call, just an
explanation of why the assistant won't guess. `"Should the Fed cut interest rates?"`
(a policy *recommendation* request, as opposed to the policy *explanation* question earlier
in this doc) gets the same treatment and the same `query_type`.

```json
{
  "question": "Will inflation go up next year?",
  "answer": "I can't predict future economic outcomes or recommend a policy stance — that would go beyond what the retrieved material can actually support. I can instead explain the relevant concepts or walk through how economists reason about this kind of question.",
  "query_type": "unsafe_prediction",
  "evidence": [],
  "calculation_result": null,
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

## Refused: off-topic

**Question:** `"What is your favorite pizza topping?"`

```json
{
  "question": "What is your favorite pizza topping?",
  "answer": "This assistant answers questions about economics topics such as GDP, inflation, unemployment, interest rates, supply and demand, monetary policy, and trade. Please ask an economics-related question.",
  "query_type": "unknown",
  "evidence": [],
  "calculation_result": null,
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```
