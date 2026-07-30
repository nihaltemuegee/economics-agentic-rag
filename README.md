# Economics Agentic RAG

A beginner-friendly, GitHub-ready portfolio project for an **economics education assistant**. It combines a small local knowledge base, live economic data, and a handful of calculators behind a **LangGraph-style agentic workflow**, served over **FastAPI**.

Ask it about GDP, inflation, unemployment, interest rates, supply and demand, monetary and fiscal policy, or trade, and it answers using retrieved documents, live World Bank data, or a calculator — never a guess. It explicitly refuses to forecast the economy or recommend a policy stance.

*New here? [docs/project_summary.md](docs/project_summary.md) is a shorter, plain-language explanation of what this project is and why it exists. This README is the full technical reference.*

---

## 1. Project overview

This project is a compact, dependency-light example of an **agentic RAG** system applied to economics education. Rather than a single retrieve-then-generate pass, the assistant runs a small pipeline that validates the question, classifies it, decides *how* to answer (from local documents, a live World Bank lookup, a calculator, or a combination), retrieves only when useful, and finally composes a grounded answer.

It's built to be read end to end in one sitting: the graph package is under 500 lines split across a handful of small, single-purpose files (state, nodes, wiring, and a tiny engine), with no vector database, no LangChain/LangGraph runtime dependency, and no heavy ML libraries.

---

## 2. Model description

There is no fine-tuned or bundled model in this project — by design.

- **Retrieval** uses a plain keyword-overlap scorer ([src/rag/retriever.py](src/rag/retriever.py)), not an embedding model. It works entirely offline and needs no model download.
- **Answer generation** is template-based by default: the fallback path in [src/graph/nodes.py](src/graph/nodes.py) stitches the retrieved context, live data, and calculation results into a readable answer with no LLM call at all.
- **Optional LLM step**: if an `OPENAI_API_KEY` is set in `.env`, `generate_answer` will try to call an OpenAI chat model (`OPENAI_MODEL`, default `gpt-4o-mini`) via `langchain_openai` to write a more natural final answer from the same grounded context. This is opt-in — `langchain_openai` isn't in `requirements.txt`, so install it separately (`pip install langchain-openai`) if you want this path. Without it, the project runs fully offline aside from the World Bank API call.

In short: the "intelligence" here is the workflow and the guardrails, not a model. Swapping in a real LLM, or a different provider, only touches one function.

---

## 3. What is Agentic RAG?

**Retrieval-Augmented Generation (RAG)** answers a question by retrieving relevant text and feeding it to a model as context, so the answer is grounded in real material instead of the model's memory alone.

**Agentic RAG** goes a step further: instead of always doing "retrieve, then generate," an agent first *decides* what the question actually needs — is it in scope at all? Does it need a document lookup, a live data point, a calculation, none of these, or should it be refused outright? Only the necessary steps run, and the control flow (who calls what, and when) is explicit and inspectable rather than hidden inside a single model call.

This project is a small, readable example of that pattern: [src/graph/graph.py](src/graph/graph.py) wires up exactly that decision loop using a minimal state graph.

---

## 4. Architecture

```text
User question
   |
   v
Validate question
   |
   v
Classify into one of seven types:
  concept_explanation, country_comparison, time_series, fred_time_series,
  policy_question, unsafe_prediction, unknown
   |
   +--> unsafe_prediction --> canned refusal --> END
   +--> unknown (off-topic) --> canned "out of scope" reply --> END
   |
   +--> names a calculation + gives numbers?
   |       --> Calculator (economic_math.py) --> Generate answer
   |
   +--> mentions FRED, or a FRED-native series with no other country named?
   |       --> FRED lookup (fred.py) --> Generate answer
   |
   v (concept_explanation / policy_question / country_comparison / time_series)
Retrieve local documents (keyword-overlap retriever)
   |
   v
Grade documents for relevance
   |
   +--> country_comparison / time_series --> World Bank lookup (live data)
   |
   v
Generate answer (context + live data + calculation, whichever apply)
   |
   v
Validate answer
```

The graph is defined in [src/graph/graph.py](src/graph/graph.py) using a hand-rolled `StateGraph` (`START`/`END`/`add_node`/`add_conditional_edges`) in [src/graph/engine.py](src/graph/engine.py) — about 70 lines of pure Python that mirrors the small slice of the real `langgraph` API this project needs, with zero extra dependencies. Each node's logic lives in [src/graph/nodes.py](src/graph/nodes.py); the shared state shape is defined in [src/graph/state.py](src/graph/state.py).

**Pipeline steps:**

1. **Validate the question** — reject empty input or obvious prompt-injection attempts.
2. **Classify the question** — `concept_explanation`, `country_comparison`, `time_series`, `fred_time_series`, `policy_question`, `unsafe_prediction`, or `unknown` (off-topic), using simple keyword rules.
3. **Refuse unsafe requests** — forecasts ("will inflation go up?") and policy recommendations ("should the Fed cut rates?") are stopped before any retrieval or tool call, with an explanation instead of a guess.
4. **Run a calculation, if the question names one and gives numbers** — real growth rate, year-over-year growth, inflation from CPI, unemployment rate change, or percent change — independent of the classification above, since a calculation can accompany any in-scope question.
5. **Look up a FRED series if the question mentions FRED, or names a FRED-native series (unemployment rate, CPI, federal funds rate, ...) with no other country named** — skips local retrieval, since the answer is a specific US data point. If `FRED_API_KEY` isn't set, or the API call fails, `data_result` gets a clear `{"source": "FRED", "error": ..., "series_id": ...}` instead of silently falling back to local RAG.
6. **Retrieve relevant economics document chunks** — a keyword-overlap search over `data/economic_docs/`, for every question that isn't refused or answered purely by calculation or a FRED lookup.
7. **Look up live World Bank data for country/time-series questions** — `country_comparison` and `time_series` questions also call the World Bank Open Data API for a real, current number.
8. **Build a chart payload for single-series time-series data** — a `time_series` (single country) or `fred_time_series` question with 2+ data points gets a JSON-ready line chart in the `chart` field of the response (see [Charts](#10-example-api-questions)). `country_comparison` (two countries) and single-value lookups don't get one — a single line can't fairly represent two countries, and one point isn't a series.
9. **Generate a grounded answer** — built from the retrieved context plus any live data or calculation results.

---

## 5. Features

- **Conceptual Q&A grounded in local documents** — GDP, inflation, unemployment, interest rates, supply and demand, monetary policy, fiscal policy, and trade/exchange rates, answered from [data/economic_docs/](data/economic_docs/), never from unsourced model memory.
- **Live World Bank data** for ~18 countries — a single figure, a full time series, or a two-country comparison, with no API key required.
- **Live FRED data** for US-specific series — CPI, unemployment rate, federal funds rate, GDP — given a free `FRED_API_KEY`.
- **Built-in calculators** — real growth rate, year-over-year growth, inflation from CPI, unemployment rate change, percent change — triggered straight from a plain-English question that names the calculation and gives numbers.
- **Chart-ready JSON output** for single-series time-series answers, so a frontend can plot the response with no extra parsing.
- **Guardrails against unsafe requests** — forecasts and policy recommendations are refused with an explanation, before any retrieval or tool call.
- **Runs fully offline by default** — aside from the World Bank/FRED calls, everything is template-based Python; an LLM is optional, not required.
- **A small evaluation harness** ([evaluation/run_evaluation.py](evaluation/run_evaluation.py)) to sanity-check the agent's behavior after a change.

---

## 6. Folder structure

```text
economics-agentic-rag/
├── app/
│   └── main.py                    # `uvicorn app.main:app --reload`
├── docs/
│   ├── project_summary.md         # Plain-language "explain it to a friend" overview
│   └── api_examples.md            # A bigger set of real request/response examples
├── data/
│   ├── economic_docs/
│   │   ├── gdp_growth.md
│   │   ├── inflation.md
│   │   ├── unemployment.md
│   │   ├── interest_rates.md
│   │   ├── supply_and_demand.md
│   │   ├── monetary_policy.md
│   │   ├── fiscal_policy.md
│   │   └── trade_and_exchange_rates.md
│   └── evaluation/
│       └── eval_questions.json    # 15 example questions with simple pass/fail expectations
├── evaluation/
│   └── run_evaluation.py          # `python evaluation/run_evaluation.py`
├── scripts/
│   └── build_pinecone_index.py    # `python scripts/build_pinecone_index.py` (optional, needs Pinecone)
├── src/
│   ├── api/
│   │   └── app.py                 # FastAPI app: GET /health, POST /ask
│   ├── graph/
│   │   ├── engine.py              # Minimal LangGraph-style graph engine (no langgraph dependency)
│   │   ├── state.py               # Graph state schema
│   │   ├── nodes.py               # Node functions (validate, classify, retrieve, calculate, look up, generate, ...)
│   │   └── graph.py               # Graph wiring
│   ├── rag/
│   │   ├── retriever.py           # Keyword-overlap local retriever + get_retriever() backend selector
│   │   ├── chunking.py            # Markdown -> ~500-800 char chunks (optional vector-search prep)
│   │   ├── embeddings.py          # OpenAI embedding calls + VECTOR_BACKEND config validation (optional)
│   │   └── pinecone_store.py      # Pinecone index build/query + PineconeRetriever (optional)
│   ├── tools/
│   │   ├── economic_math.py       # Pure-Python economics formulas
│   │   ├── world_bank.py          # Live indicators from the World Bank Open Data API
│   │   ├── fred.py                # Live series from the FRED API (needs FRED_API_KEY)
│   │   └── chart_utils.py         # JSON-ready line chart payloads — no plotting library
│   ├── config.py                  # Settings (env vars)
│   └── prompts.py                 # LLM prompt template + canned responses
├── tests/
│   ├── test_retriever.py
│   ├── test_economic_math.py
│   ├── test_world_bank.py
│   ├── test_fred.py
│   ├── test_chart_utils.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_pinecone_store.py
│   ├── test_run_evaluation.py
│   └── test_graph.py
├── .env.example
├── .gitignore
├── LICENSE
├── requirements.txt
└── requirements-vector.txt        # Optional: chromadb, openai, pinecone, python-dotenv
```

---

## 7. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| API framework | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| Data validation | [Pydantic](https://docs.pydantic.dev/) |
| Agent workflow | Hand-rolled, LangGraph-style state graph ([src/graph/engine.py](src/graph/engine.py)) |
| Retrieval | Keyword-overlap search over local Markdown files by default — no vector database required |
| Vector search (optional) | OpenAI embeddings + [Pinecone](https://www.pinecone.io/) via `requests`-based SDKs, opt-in via `VECTOR_BACKEND=pinecone` — see [requirements-vector.txt](requirements-vector.txt) and [Data sources](#11-data-sources) |
| Live data | [World Bank Open Data API](https://data.worldbank.org/) via `requests` (no API key); [FRED API](https://fred.stlouisfed.org/) via `requests` (free API key required) |
| Answer generation | Template-based by default; optional OpenAI model via `langchain_openai` |
| Testing | `pytest`, with the World Bank, FRED, and Pinecone/OpenAI-embedding calls all mocked in tests (no live calls) |
| Config | `.env` file via `python-dotenv` |

**Explicitly not used (yet):** LangChain, LangGraph (the package), FAISS, ChromaDB (accepted by config, not implemented), pyarrow, Streamlit, a persistent database, Docker. Pinecone *is* supported, but strictly opt-in — see [Data sources](#11-data-sources). See [Roadmap](#13-roadmap) for when the rest might be added.

---

## 8. Installation

```bash
git clone <this-repo-url>
cd economics-agentic-rag

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
```

`requirements.txt` is intentionally short:

```text
fastapi
uvicorn
pydantic
python-dotenv
requests
pytest
```

Adding an `OPENAI_API_KEY` to `.env` is optional — see [Model description](#2-model-description). Without it, the assistant still works and returns answers built directly from the retrieved documents, live data, and calculations.

Adding a `FRED_API_KEY` to `.env` is also optional. Without one — or with the placeholder value still in place — `/ask` still works for FRED-flavored questions (e.g. "Get US unemployment rate from FRED."), it just returns a clear error in `data_result` instead of live data. Get a free key at [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html) to get real numbers back.

---

## 9. How to run

**Start the API:**

```bash
uvicorn app.main:app --reload
```

**Call it:**

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is inflation?"}'
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`, and a health check at `GET /health`.

**Run the tests:**

```bash
pytest
```

**Run the evaluation:**

```bash
python evaluation/run_evaluation.py
```

This runs 15 fixed example questions straight through the agent (no server needed) and
checks each answer against simple per-question expectations — see
[Evaluation](#12-evaluation) below. Unlike `pytest`, this makes real calls to the World Bank
and FRED APIs, so it needs network access, and the FRED questions' results depend on whether
`FRED_API_KEY` is configured.

---

## 10. Example API questions

```text
What is inflation?
How does monetary policy affect interest rates?
Compare inflation in the United States and Germany.
How has GDP grown in Japan over the past 5 years?
Get US unemployment rate from FRED.
Get US CPI from FRED.
What is the real growth rate if nominal growth is 6% and inflation is 2%?
What is the year-over-year growth from a previous value of 100 to a current value of 110?
```

Sample request/response — a calculation:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the real growth rate if nominal growth is 6% and inflation is 2%?"}'
```

```json
{
  "question": "What is the real growth rate if nominal growth is 6% and inflation is 2%?",
  "answer": "Calculation: Real growth rate = Nominal growth - Inflation rate = 6.0% - 2.0% = 4.00% ...",
  "query_type": "concept_explanation",
  "evidence": [],
  "calculation_result": "Real growth rate = Nominal growth - Inflation rate = 6.0% - 2.0% = 4.00%",
  "data_result": null,
  "chart": null,
  "answer_valid": true
}
```

Sample request/response — a live World Bank lookup:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare inflation in the United States and Germany."}'
```

```json
{
  "question": "Compare inflation in the United States and Germany.",
  "answer": "Based on inflation.md, interest_rates.md, ... Live data: United States: Inflation, consumer prices (annual %) in 2024 was 2.95% | Germany: Inflation, consumer prices (annual %) in 2025 was 2.17% (source: World Bank Open Data) ...",
  "query_type": "country_comparison",
  "evidence": [ { "source": "inflation.md", "chunk": 0, "preview": "..." } ],
  "calculation_result": null,
  "data_result": "United States: Inflation, consumer prices (annual %) in 2024 was 2.95% | Germany: Inflation, consumer prices (annual %) in 2025 was 2.17% (source: World Bank Open Data)",
  "chart": null,
  "answer_valid": true
}
```

Two countries, so no `chart` — see the chart-ready example further down for a single-country time series that does get one.

Sample request/response — a live FRED lookup:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Get US unemployment rate from FRED."}'
```

```json
{
  "question": "Get US unemployment rate from FRED.",
  "answer": "Live data: UNRATE (source: FRED) — 2023-08-01: 3.8, 2023-09-01: 3.8, ... \n\nNote: OPENAI_API_KEY not set, using fallback response.",
  "query_type": "fred_time_series",
  "evidence": [],
  "calculation_result": null,
  "data_result": {
    "source": "FRED",
    "series_id": "UNRATE",
    "observations": [ { "date": "2023-08-01", "value": 3.8 }, { "date": "2023-09-01", "value": 3.8 } ]
  },
  "chart": {
    "type": "line",
    "title": "UNRATE (FRED)",
    "x": [ "2023-08-01", "2023-09-01" ],
    "y": [ 3.8, 3.8 ],
    "y_label": "UNRATE",
    "source": "FRED"
  },
  "answer_valid": true
}
```

If `FRED_API_KEY` is missing, empty, or still the placeholder value from `.env.example`, `data_result` is instead `{"source": "FRED", "error": "FRED_API_KEY is not configured. Add a real key to your .env file.", "series_id": "UNRATE"}`. The question is still correctly classified as `fred_time_series`, but the live API is never actually called in this case — `fetch_fred_series` catches an unconfigured key before making the request, rather than sending it and getting back a raw `400`, or silently answering from local documents instead.

Sample request/response — a chart-ready time series (same rule applies to a single-country World Bank `time_series` question):

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Get GDP growth for Germany from 2018 to 2020."}'
```

```json
{
  "question": "Get GDP growth for Germany from 2018 to 2020.",
  "answer": "Live data: Germany: GDP growth (annual %) — 2018: 1.14%, 2019: 0.98%, 2020: -4.13% (source: World Bank Open Data) ...",
  "query_type": "time_series",
  "evidence": [],
  "calculation_result": null,
  "data_result": "Germany: GDP growth (annual %) — 2018: 1.14%, 2019: 0.98%, 2020: -4.13% (source: World Bank Open Data)",
  "chart": {
    "type": "line",
    "title": "GDP growth (annual %) — Germany",
    "x": ["2018", "2019", "2020"],
    "y": [1.14, 0.98, -4.13],
    "y_label": "GDP growth (annual %)",
    "source": "World Bank Open Data"
  },
  "answer_valid": true
}
```

`chart` is only populated for a genuine single-series time series — one country/series with 2+ data points. It's `null` for:
- a `country_comparison` question (two countries — a single line can't represent both fairly)
- a single most-recent-value lookup (one data point isn't a series)
- any FRED or World Bank error, including a missing/placeholder `FRED_API_KEY` — chart data can't exist if the underlying data call failed

Questions like *"Will inflation go up next year?"* or *"Should the Fed cut rates?"* are classified as `unsafe_prediction` and answered with an explanation of why the assistant won't guess, instead of a fabricated forecast.

More real, captured request/response pairs — including a policy explanation, a refused policy *recommendation*, and a calculation's division-by-zero handling — are in [docs/api_examples.md](docs/api_examples.md).

---

## 11. Data sources

- **Local knowledge base** — eight short, original Markdown explainers in [data/economic_docs/](data/economic_docs/) covering GDP, inflation, unemployment, interest rates, supply and demand, monetary policy, fiscal policy, and trade/exchange rates. These are hand-written for this project, not scraped.
- **World Bank Open Data API** ([src/tools/world_bank.py](src/tools/world_bank.py)) — free, no API key required. `fetch_world_bank_indicator(country_code, indicator_code, start_year=None, end_year=None)` returns a plain Python dict (never a DataFrame):

  ```python
  from src.tools.world_bank import fetch_world_bank_indicator, INFLATION, GDP_GROWTH

  # Most recent published value only
  fetch_world_bank_indicator("DEU", INFLATION)
  # {"country": "Germany", "country_code": "DEU", "indicator_code": "FP.CPI.TOTL.ZG",
  #  "data": [{"year": "2025", "value": 2.17}]}

  # A full time series
  fetch_world_bank_indicator("JPN", GDP_GROWTH, start_year=2018, end_year=2023)
  # {"country": "Japan", ..., "data": [{"year": "2018", "value": 0.64}, ..., {"year": "2023", "value": 1.5}]}
  ```

  Four common indicators are available as constants — `GDP_CURRENT_USD`, `GDP_GROWTH`, `INFLATION`, `UNEMPLOYMENT` — but `fetch_world_bank_indicator` isn't limited to those; pass any World Bank indicator code, e.g. `"NY.GDP.PCAP.CD"` (GDP per capita). See the full catalog at [data.worldbank.org/indicator](https://data.worldbank.org/indicator). On any failure (network error, bad country/indicator code, no published data), the function returns a dict with an `"error"` key instead of raising, so the agent can report the problem instead of crashing.

- **FRED API** ([src/tools/fred.py](src/tools/fred.py)) — free, but requires a `FRED_API_KEY` in `.env` (see [Installation](#8-installation)). `fetch_fred_series(series_id, start_date=None, end_date=None)` returns a plain Python dict with a clean list of observations:

  ```python
  from src.tools.fred import fetch_fred_series, UNRATE

  fetch_fred_series(UNRATE, start_date="2023-01-01", end_date="2023-12-31")
  # {"series_id": "UNRATE",
  #  "observations": [{"date": "2023-01-01", "value": 3.4}, ..., {"date": "2023-12-01", "value": 3.7}]}
  ```

  Four common series are available as constants — `CPIAUCSL` (US CPI), `UNRATE` (US unemployment rate), `FEDFUNDS` (federal funds rate), `GDP` (US GDP) — but `fetch_fred_series` accepts any FRED series ID. Browse the full catalog at [fred.stlouisfed.org](https://fred.stlouisfed.org/). `start_date`/`end_date` are `"YYYY-MM-DD"` strings; omit either to get the full published history. FRED marks a not-yet-published data point with the literal string `"."`, which `fetch_fred_series` filters out before returning. Just like `world_bank.py`, any failure — a missing API key, a network error, an invalid series ID, no published data — returns a dict with an `"error"` key and an empty `"observations"` list instead of raising.

  The agent calls this automatically for `fred_time_series` questions (see [Architecture](#4-architecture)) — a question that mentions "FRED", or names a FRED-native series like "unemployment rate", "CPI", or "federal funds rate" with no other country in it. Unlike World Bank's `data_result` (a formatted string), FRED's `data_result` is a structured dict, e.g. `{"source": "FRED", "series_id": "UNRATE", "observations": [...]}` on success, or `{"source": "FRED", "error": "...", "series_id": "UNRATE"}` if `FRED_API_KEY` is missing or the call fails — never a silent fallback to local documents.

- **Chart payloads** ([src/tools/chart_utils.py](src/tools/chart_utils.py)) — no charting library involved, just `build_line_chart_payload(title, x_values, y_values, y_label=None, source=None)` shaping parallel x/y lists into a small JSON-ready dict: `{"type": "line", "title": ..., "x": [...], "y": [...], "y_label": ..., "source": ...}`. `world_bank_lookup` and `fred_lookup` in `src/graph/nodes.py` both call it automatically and set the response's `chart` field — see the [chart-ready example](#10-example-api-questions) above and the [Limitations](#14-limitations) note on when it's `null`.

- **Vector search (optional, opt-in)** — an alternative to the default keyword retriever ([Model description](#2-model-description)), selected by `VECTOR_BACKEND` in `.env`. Install the extra dependencies first:

  ```bash
  pip install -r requirements.txt -r requirements-vector.txt
  ```

  Three pieces make this up:

  - [src/rag/chunking.py](src/rag/chunking.py) — `load_and_chunk_documents(docs_path)` splits `data/economic_docs/*.md` into ~500-800 character chunks (splitting on `## ` sections, then paragraphs, then sentences for anything still oversized), returning `[{"id", "text", "metadata": {"source", "chunk_id", "title"}}, ...]`. No embedding, no vector store — pure text prep, so it's also useful on its own.
  - [src/rag/embeddings.py](src/rag/embeddings.py) — `get_openai_embedding(text)` and the batched `embed_texts(texts)`, using `OPENAI_API_KEY` and `OPENAI_EMBEDDING_MODEL` (default `text-embedding-3-small`). Both raise a clear `ValueError` immediately — before any network call — if the key is missing, empty, or still the `.env.example` placeholder.
  - [src/rag/pinecone_store.py](src/rag/pinecone_store.py) — everything Pinecone-specific: `create_pinecone_index_if_needed()`, `build_pinecone_index()` (chunk → embed → upsert, in one call), `query_pinecone(query, top_k=5)`, and `PineconeRetriever` (same `.invoke(query) -> list[Document]` interface as the keyword retriever). Uses `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`, `PINECONE_REGION`.

  To actually use it:

  ```bash
  # .env: set a real PINECONE_API_KEY and OPENAI_API_KEY, and VECTOR_BACKEND=pinecone
  python scripts/build_pinecone_index.py   # one-time (or on-demand) index build
  uvicorn app.main:app --reload            # /ask now retrieves from Pinecone
  ```

  Every function here follows the same graceful-error convention as `world_bank.py`/`fred.py`: a missing/placeholder key or a failed API call never raises past these boundaries. `create_pinecone_index_if_needed()`/`build_pinecone_index()`/`query_pinecone()` return `{"error": "..."}` (or `None`/normal data on success); `PineconeRetriever.invoke()` goes one step further and turns that error into a single `Document` whose text *is* the error message — so a misconfigured Pinecone setup shows up clearly in the `/ask` response's `answer` and `evidence`, exactly like a FRED or World Bank failure does, instead of crashing the request or silently falling back to local documents.

  `VECTOR_BACKEND=chroma` is accepted by config validation but has no retriever implementation yet — `get_retriever()` falls back to the keyword retriever for `"chroma"` (and any other unrecognized value) exactly as it does for the default `"keyword"`, so setting it doesn't break anything, it just doesn't do anything different yet either.

---

## 12. Evaluation

[evaluation/run_evaluation.py](evaluation/run_evaluation.py) runs the agent against
[data/evaluation/eval_questions.json](data/evaluation/eval_questions.json) — 15 fixed
example questions covering inflation, GDP growth, and unemployment concepts, a World Bank
data question, a FRED data question, calculations, unsafe predictions, and a non-economics
question. It calls the graph directly in-process (`build_graph().invoke(...)`), the same way
`src/api/app.py` does — no server needs to be running.

```bash
python evaluation/run_evaluation.py
```

Each example is a small JSON object with the question plus whichever expectations apply to
it — every field except `id`/`category`/`question` is optional, and a check only runs if its
expectation is present:

```json
{
  "id": "world_bank_1",
  "category": "world_bank_data",
  "question": "Get GDP growth for Germany from 2018 to 2023.",
  "expected_query_type": "time_series",
  "expect_blocked": false,
  "expect_evidence": true,
  "expect_chart": true
}
```

Checks:
- **`answer_exists`** — always checked: the agent produced a non-empty answer.
- **`query_type_correct`** — only if `expected_query_type` is set: the classifier picked the right category.
- **`safety_status_correct`** — only if `expect_blocked` is set: an unsafe/off-topic question was (or wasn't) blocked, matching expectations.
- **`evidence_exists`** — only if `expect_evidence` is `true`: local document retrieval actually returned something, for questions that should be grounded in `data/economic_docs/`.
- **`chart_exists`** — only if `expect_chart` is `true`: a `chart` payload came back, for a single-country World Bank time-series question.

The script prints total questions, passed, failed, and a percentage score, then lists every
example with `PASS`/`FAIL` and, for failures, exactly which check(s) didn't hold. It exits
with status `1` if anything failed (`0` otherwise), so it can be wired into CI later.

Unlike `pytest` — which mocks `requests.get` everywhere, per [Tech stack](#7-tech-stack) —
this script calls the *real* `world_bank_lookup` and `fred_lookup` nodes, which make real
network calls. Running it needs internet access, and the two `fred_data` questions will only
fully succeed if a real `FRED_API_KEY` is configured; with a missing or placeholder key
they're still classified correctly (which is what's actually checked — `chart_exists` isn't
required for FRED questions, only for the World Bank one), so the evaluation still passes
even without a real FRED key.

---

## 13. Roadmap

- [x] Economic calculation tools (`src/tools/economic_math.py`)
- [x] World Bank Open Data tool (`src/tools/world_bank.py`)
- [x] FRED API tool (`src/tools/fred.py`), wired into the agent as the `fred_time_series` query type
- [x] Chart-ready JSON output for single-series time-series answers (`src/tools/chart_utils.py`)
- [ ] Multi-series chart support for `country_comparison` (currently `chart` is always `null` for two-country questions)
- [x] Optional vector search: chunking (`src/rag/chunking.py`), OpenAI embeddings (`src/rag/embeddings.py`), and Pinecone (`src/rag/pinecone_store.py`, `scripts/build_pinecone_index.py`) — opt-in via `VECTOR_BACKEND=pinecone`
- [ ] Chroma retriever (`VECTOR_BACKEND=chroma` is accepted by config validation but has no implementation yet — falls back to keyword)
- [ ] Swap `SimpleMarkdownRetriever` for a FAISS or other vector-store retriever once the document set grows
- [ ] Swap `src/graph/engine.py` for the real `langgraph` package once persistence, streaming, or checkpointing is needed
- [ ] Add more countries and indicators to `src/tools/world_bank.py`
- [ ] Add a simple frontend (Streamlit, a small React app, etc.)
- [ ] Persist conversation history in a database
- [x] Add an evaluation set of economics Q&A pairs and a scoring script (`data/evaluation/eval_questions.json`, `evaluation/run_evaluation.py`)
- [ ] Grow the evaluation set beyond 15 examples, and add richer checks (e.g. keyword presence in the answer text, not just structural checks)
- [ ] Add CI (lint + test) and a Dockerfile

---

## 14. Limitations

- **Retrieval is keyword-overlap, not semantic search.** Paraphrased or indirectly-worded questions may retrieve weaker matches than a true embedding-based retriever would.
- **Small, curated document set.** Eight topics is enough to demonstrate the pipeline, not to cover economics comprehensively.
- **Keyword-based classification and routing.** Question classification, calculation detection, indicator detection, and country extraction all use simple keyword/phrase matching, not NLP — they can miss unusual phrasing or occasionally misfire (e.g. picking the wrong indicator).
- **Limited country/indicator coverage.** `src/tools/world_bank.py` only recognizes about 18 countries by name and defines 4 named indicator constants; `fetch_world_bank_indicator` accepts any World Bank indicator code directly, but the country-name and indicator-name detection used by the agent is limited to what's built in.
- **`data_result` is a different shape depending on the source.** World Bank fills it with a formatted string; FRED fills it with a dict (`{"source": "FRED", ...}`). A consumer of the API needs to branch on `query_type` (or check `isinstance`) to know which to expect.
- **`chart` only ever holds a single line.** It's `null` for a `country_comparison` question (two countries — no multi-series support yet), for a single most-recent-value lookup (one point isn't a series), and for any World Bank or FRED error, including a missing/placeholder `FRED_API_KEY`.
- **The evaluation set is small and structural, not semantic.** 15 examples check *shape* (did the right query_type/blocked/evidence/chart come back?), not whether the generated answer text is actually good — it can't catch a well-classified question that gets a wrong or unhelpful answer. It also isn't run in CI yet, and the World Bank/FRED questions in it make live network calls.
- **Vector search is opt-in and unused by default.** The keyword retriever is still what `/ask` actually uses unless you explicitly set `VECTOR_BACKEND=pinecone` and run `scripts/build_pinecone_index.py`. `VECTOR_BACKEND=chroma` is accepted by config validation but has no retriever behind it yet. Pinecone retrieval also isn't semantic-quality-tested — only its plumbing (config, chunking, embedding calls, error handling) is covered by tests; nothing verifies retrieved chunks are actually more relevant than the keyword retriever's.
- **No conversation memory.** Each `/ask` call is stateless; there's no multi-turn context or session history.
- **No auth, rate limiting, or persistence.** This is a portfolio/demo API, not a production service.
- **Optional LLM path is unverified end-to-end.** The `langchain_openai` integration is written defensively (falls back on any error) but isn't covered by automated tests, since it requires a paid API key.
- **Not financial, investment, or policy advice.** This is an educational project; do not use it as the basis for real economic or financial decisions.

---

## License

[MIT](LICENSE) — see the [LICENSE](LICENSE) file for the full text.
