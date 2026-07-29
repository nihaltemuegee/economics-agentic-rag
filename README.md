# Economics Agentic RAG

A beginner-friendly, GitHub-ready portfolio project for an **economics education assistant**. It combines a small local knowledge base, live economic data, and a handful of calculators behind a **LangGraph-style agentic workflow**, served over **FastAPI**.

Ask it about GDP, inflation, unemployment, interest rates, supply and demand, monetary and fiscal policy, or trade, and it answers using retrieved documents, live World Bank data, or a calculator — never a guess. It explicitly refuses to forecast the economy or recommend a policy stance.

---

## 1. Project overview

This project is a compact, dependency-light example of an **agentic RAG** system applied to economics education. Rather than a single retrieve-then-generate pass, the assistant runs a small pipeline that validates the question, checks it's in scope, decides *how* to answer (from local documents, a live data lookup, a calculation, or a combination), retrieves only when useful, and finally composes a grounded answer.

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
Classify: is this an economics question?
   |
   v
Route query type (general Q&A / live data lookup / calculation / blocked)
   |
   +--> blocked (prediction or policy advice) --> canned refusal --> END
   |
   v (continue)
Retrieve local documents (keyword-overlap retriever)
   |
   v
Grade documents for relevance
   |
   +--> Live data lookup (World Bank API)
   +--> Calculator (real interest rate, etc.)
   +--> (neither, if general Q&A)
                |
                v
       Generate answer
                |
                v
       Validate answer
```

The graph is defined in [src/graph/graph.py](src/graph/graph.py) using a hand-rolled `StateGraph` (`START`/`END`/`add_node`/`add_conditional_edges`) in [src/graph/engine.py](src/graph/engine.py) — about 70 lines of pure Python that mirrors the small slice of the real `langgraph` API this project needs, with zero extra dependencies. Each node's logic lives in [src/graph/nodes.py](src/graph/nodes.py); the shared state shape is defined in [src/graph/state.py](src/graph/state.py).

**Pipeline steps:**

1. **Validate the question** — reject empty input or obvious prompt-injection attempts.
2. **Check whether it's economics-related** — otherwise, explain the assistant's scope.
3. **Classify the query type** — general Q&A, a live data lookup, a calculation, or a blocked prediction/policy-advice request.
4. **Retrieve relevant economics document chunks** — a keyword-overlap search over `data/economic_docs/`.
5. **Use simple economic calculation tools when needed** — real interest rate, rule of 72, purchasing power, GDP per capita, YoY growth, and more, or a live indicator lookup.
6. **Generate a grounded answer** — built from the retrieved context plus any tool results.
7. **Avoid unsupported predictions or policy advice** — questions asking the assistant to forecast the economy or recommend a policy are stopped before retrieval and answered with a canned explanation instead.

---

## 5. Folder structure

```text
economics-agentic-rag/
├── app/
│   └── main.py                    # `uvicorn app.main:app --reload`
├── data/
│   └── economic_docs/
│       ├── gdp_growth.md
│       ├── inflation.md
│       ├── unemployment.md
│       ├── interest_rates.md
│       ├── supply_and_demand.md
│       ├── monetary_policy.md
│       ├── fiscal_policy.md
│       └── trade_and_exchange_rates.md
├── src/
│   ├── api/
│   │   └── app.py                 # FastAPI app: GET /health, POST /ask
│   ├── graph/
│   │   ├── engine.py              # Minimal LangGraph-style graph engine (no langgraph dependency)
│   │   ├── state.py               # Graph state schema
│   │   ├── nodes.py               # Node functions (validate, route, retrieve, generate, ...)
│   │   └── graph.py               # Graph wiring
│   ├── rag/
│   │   └── retriever.py           # Keyword-overlap local document retriever
│   ├── tools/
│   │   ├── economic_math.py       # Pure-Python economics formulas
│   │   └── economic_indicators.py # Live indicators from the World Bank API
│   ├── config.py                  # Settings (env vars)
│   └── prompts.py                 # LLM prompt template + canned responses
├── tests/
│   ├── test_retriever.py
│   ├── test_economic_math.py
│   └── test_graph.py
├── .env.example
└── requirements.txt
```

---

## 6. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| API framework | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| Data validation | [Pydantic](https://docs.pydantic.dev/) |
| Agent workflow | Hand-rolled, LangGraph-style state graph ([src/graph/engine.py](src/graph/engine.py)) |
| Retrieval | Keyword-overlap search over local Markdown files — no vector database |
| Live data | [World Bank Open Data API](https://data.worldbank.org/) via `requests` (no API key) |
| Answer generation | Template-based by default; optional OpenAI model via `langchain_openai` |
| Testing | `pytest` |
| Config | `.env` file via `python-dotenv` |

**Explicitly not used (yet):** LangChain, LangGraph (the package), FAISS or any vector database, pyarrow, Streamlit, a persistent database. See [Roadmap](#11-roadmap) for when these might be added.

---

## 7. Installation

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

---

## 8. How to run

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

---

## 9. Example API questions

```text
What is inflation?
How does monetary policy affect interest rates?
What is the current inflation rate in the United States?
What is the real interest rate if the nominal rate is 5% and inflation is 3%?
How long does it take to double my money at a rule of 72 growth rate of 8%?
What is GDP and why does real GDP matter?
```

Sample request/response:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the real interest rate if the nominal rate is 5% and inflation is 3%?"}'
```

```json
{
  "question": "What is the real interest rate if the nominal rate is 5% and inflation is 3%?",
  "answer": "... Calculation: Real interest rate = Nominal rate - Inflation rate = 5.0% - 3.0% = 2.00% ...",
  "query_type": "calculation",
  "evidence": [ { "source": "interest_rates.md", "chunk": 0, "preview": "..." } ],
  "data_result": null,
  "calculation_result": "Real interest rate = Nominal rate - Inflation rate = 5.0% - 3.0% = 2.00%",
  "answer_valid": true
}
```

Questions like *"Will inflation go up next year?"* or *"Should the Fed cut rates?"* are recognized as predictions/policy advice and answered with an explanation of why the assistant won't guess, instead of a fabricated forecast.

---

## 10. Data sources

- **Local knowledge base** — eight short, original Markdown explainers in [data/economic_docs/](data/economic_docs/) covering GDP, inflation, unemployment, interest rates, supply and demand, monetary policy, fiscal policy, and trade/exchange rates. These are hand-written for this project, not scraped.
- **World Bank Open Data API** ([src/tools/economic_indicators.py](src/tools/economic_indicators.py)) — free, no API key required. The agent's live-data node uses three named indicators:
  - `FP.CPI.TOTL.ZG` — Inflation, consumer prices (annual %)
  - `NY.GDP.MKTP.KD.ZG` — GDP growth (annual %)
  - `SL.UEM.TOTL.ZS` — Unemployment, total (% of labor force)

  The lower-level `fetch_indicator(country_code, indicator_code)` function isn't limited to those three — it accepts any World Bank indicator code, e.g. `NY.GDP.MKTP.CD` (GDP, current US$). See the full catalog at [data.worldbank.org/indicator](https://data.worldbank.org/indicator).

---

## 11. Roadmap

- [ ] Swap `SimpleMarkdownRetriever` for a FAISS or other vector-store retriever once the document set grows
- [ ] Swap `src/graph/engine.py` for the real `langgraph` package once persistence, streaming, or checkpointing is needed
- [ ] Add more countries and indicators to `src/tools/economic_indicators.py`
- [ ] Add a simple frontend (Streamlit, a small React app, etc.)
- [ ] Persist conversation history in a database
- [ ] Add an evaluation set of economics Q&A pairs and a scoring script
- [ ] Add CI (lint + test) and a Dockerfile
- [ ] Support an additional live data source (e.g. FRED) alongside the World Bank

---

## 12. Limitations

- **Retrieval is keyword-overlap, not semantic search.** Paraphrased or indirectly-worded questions may retrieve weaker matches than a true embedding-based retriever would.
- **Small, curated document set.** Eight topics is enough to demonstrate the pipeline, not to cover economics comprehensively.
- **Limited country/indicator coverage in the friendly wrapper.** `get_indicator()` only recognizes ~15 countries and 3 named indicators; `fetch_indicator()` is more general but still requires knowing the exact World Bank indicator code.
- **No conversation memory.** Each `/ask` call is stateless; there's no multi-turn context or session history.
- **No auth, rate limiting, or persistence.** This is a portfolio/demo API, not a production service.
- **Keyword-based guardrails.** The prediction/policy-advice guard and the economics-topic check both use keyword matching, so they can both over-trigger on some in-scope phrasing and miss cleverly-worded requests — they are not a robust safety system.
- **Optional LLM path is unverified end-to-end.** The `langchain_openai` integration is written defensively (falls back on any error) but isn't covered by automated tests, since it requires a paid API key.
- **Not financial, investment, or policy advice.** This is an educational project; do not use it as the basis for real economic or financial decisions.
