# Economics Agentic RAG

A beginner-friendly, GitHub-ready portfolio project for an **economics education assistant** built with **LangGraph**, **RAG**, and **FastAPI**.

It answers general economics questions (GDP, inflation, unemployment, interest rates, supply and demand, monetary and fiscal policy, trade) using a local knowledge base, and can optionally look up live economic indicators or run simple calculations.

---

## What this project demonstrates

- Agentic workflow orchestration with LangGraph (`StateGraph`, conditional routing)
- Retrieval-augmented generation over local markdown documents, no vector database required
- Query classification and routing (general Q&A vs. live data lookup vs. calculation)
- A live data tool using the free World Bank Open Data API (no API key needed)
- Small, dependency-free economics calculators (real interest rate, rule of 72, purchasing power, GDP per capita)
- FastAPI backend with a single `/ask` endpoint
- No heavy dependencies: no FAISS, no pyarrow, no Streamlit, no database

---

## Example questions

```text
What is inflation?
How does monetary policy affect interest rates?
What is the current inflation rate in the United States?
What is the real interest rate if the nominal rate is 5% and inflation is 3%?
How long does it take to double my money at a rule of 72 growth rate of 8%?
What is GDP and why does real GDP matter?
```

---

## Architecture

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
Route query type (general Q&A / live data lookup / calculation)
   |
   v
Retrieve local documents (keyword-overlap retriever)
   |
   v
Grade documents for relevance
   |
   +--> Live data lookup (World Bank API)  --+
   +--> Calculator (real interest rate, etc.) --+
   +--> (neither, if general Q&A)             --+
                                                |
                                                v
                                       Generate answer
                                                |
                                                v
                                       Validate answer
```

The graph is defined in [src/graph/graph.py](src/graph/graph.py); each node's logic lives in [src/graph/nodes.py](src/graph/nodes.py).

---

## Project structure

```text
economics-agentic-rag/
├── app/
│   └── main.py              # `uvicorn app.main:app --reload`
├── data/
│   └── economic_docs/       # Local knowledge base (markdown)
├── src/
│   ├── api/
│   │   └── app.py           # FastAPI app and /ask endpoint
│   ├── graph/
│   │   ├── state.py         # LangGraph state schema
│   │   ├── nodes.py         # Node functions (retrieve, route, generate, ...)
│   │   └── graph.py         # Graph wiring
│   ├── rag/
│   │   └── retriever.py     # Keyword-overlap local document retriever
│   ├── tools/
│   │   ├── econ_calculators.py  # Pure-Python economics formulas
│   │   └── world_bank.py        # Live indicators from the World Bank API
│   ├── config.py
│   └── prompts.py
└── tests/
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Adding an `OPENAI_API_KEY` to `.env` is optional. Without it, the assistant still works and returns answers built directly from the retrieved documents, live data, and calculations — it just skips the LLM-written summary.

## Run the API

```bash
uvicorn app.main:app --reload
```

Then, in another terminal:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is inflation?"}'
```

Interactive docs are available at `http://127.0.0.1:8000/docs`.

## Run the tests

```bash
pytest
```

---

## Extending this project

This project is intentionally minimal so the whole pipeline is easy to read. Natural next steps:

- Swap `SimpleMarkdownRetriever` for a FAISS or other vector-store retriever once the document set grows
- Add more countries and indicators to `src/tools/world_bank.py`
- Add a simple frontend (Streamlit, a small React app, etc.)
- Persist conversation history in a database
