# CLAUDE.md — Economics Agentic RAG

Instructions for Claude Code when working in this repository.

## About this project

Economics Agentic RAG is a beginner-friendly, GitHub-ready portfolio project: an
economics education assistant that combines a small local knowledge base, live
economic data APIs, and simple calculators behind a hand-rolled agentic
workflow, served over FastAPI.

## About the developer

The owner is developing this project using **Claude Code, Terminal, and a
browser only** — no IDE (no PyCharm, no VS Code project setup). Keep that in
mind:

- Give copy-pasteable terminal commands, not "click X in your IDE" instructions.
- Prefer editing files directly over asking the owner to navigate a project tree by hand.
- Explanations should assume comfort with the terminal but not deep prior Python/FastAPI experience.

## Working rules (always follow these)

1. **Explain before editing files.** Before making changes, describe what you're about to do and why, in plain language.
2. **Make small changes, version by version.** Don't jump ahead to a later version's work. Finish and confirm one version before starting the next.
3. **Avoid heavy dependencies.** Prefer the standard library or one small, well-known package over a heavy framework.
4. **Do not add:** FAISS, pyarrow, Docker, databases (SQL or NoSQL), or Streamlit — even if they'd be convenient. If a roadmap item seems to need one of these, propose a lighter alternative instead.
5. **Keep the project beginner-friendly.** Small files, clear names, minimal indirection. Someone should be able to read the whole codebase in one sitting.
6. **Use FastAPI for the backend.** All HTTP-facing functionality goes through the existing FastAPI app.
7. **Use lightweight local document retrieval first.** The keyword-overlap retriever in `src/rag/retriever.py` is the default retrieval mechanism — don't replace it with an embedding/vector-store retriever as part of this roadmap.
8. **Use `requests` for public economic APIs.** No heavier HTTP or API-client SDKs.
9. **Add tests after important functionality**, not before and not instead of. New tools, calculators, or graph nodes should get a corresponding test in `tests/`.
10. **After each version, summarize changed files and give commands to test.** End every version's work with: a short list of files added/changed, and the exact `curl`/`pytest`/`uvicorn` commands the owner can run to verify it themselves.

## Tech stack (current, and its ceiling)

| Layer | Choice |
|---|---|
| API framework | FastAPI + Uvicorn |
| Data validation | Pydantic |
| Agent workflow | Hand-rolled state graph (`src/graph/engine.py`) — not the `langgraph` package |
| Retrieval | Keyword-overlap search over local Markdown files — no vector database |
| Live data | `requests` against public APIs (World Bank, later FRED) — no API-key-only paid services |
| Answer generation | Template-based by default; optional OpenAI call via `langchain_openai` if `OPENAI_API_KEY` is set |
| Testing | `pytest` |
| Config | `.env` file via `python-dotenv` |

**Never add:** FAISS or any vector database, pyarrow, Docker, a database (Postgres/SQLite/Mongo/etc.), Streamlit.

## Version roadmap

Work through these in order. Do not start a version until the prior one is confirmed working.

- [x] **V1** — Basic FastAPI + local economics RAG
- [x] **V2** — Economic calculation tools
- [x] **V3** — World Bank API tool
- [ ] **V4** — FRED API tool
- [ ] **V5** — Charts / time-series output
- [ ] **V6** — Evaluation system
- [ ] **V7** — GitHub-ready final project

V1 is built and verified (`pytest` passes, `/health` and `/ask` work end to end, and the
classifier correctly routes `concept_explanation`, `country_comparison`, `time_series`,
`policy_question`, `unsafe_prediction`, and `unknown` questions).

V2 is built and verified: `src/tools/economic_math.py` has `percent_change`,
`year_over_year_growth`, `inflation_rate_from_cpi`, `real_growth_rate`, and
`unemployment_rate_change`, each with a docstring and a safe `ValueError` instead of a raw
`ZeroDivisionError`. A question that names one of these calculations and gives at least two
numbers is detected by `looks_like_calculation()` in `src/graph/nodes.py` and routed
straight to the `econ_calculator` node (skipping retrieval), independent of the V1
`query_type` classification.

V3 is built and verified: `src/tools/world_bank.py` has `fetch_world_bank_indicator(
country_code, indicator_code, start_year=None, end_year=None)`, returning plain dicts (never
a DataFrame), plus `GDP_CURRENT_USD`/`GDP_GROWTH`/`INFLATION`/`UNEMPLOYMENT` constants and a
`resolve_country_code()` helper. It replaces the old, never-wired
`src/tools/economic_indicators.py`, which has been deleted. `country_comparison` and
`time_series` questions route to the new `world_bank_lookup` node in `src/graph/nodes.py`
(via `_needs_world_bank_route` in `src/graph/graph.py`), which runs *after* local retrieval
so the answer gets both grounded context and a live number. Tests mock `requests.get` —
no live network calls during `pytest`.

Note: World Bank's public API has no documented rate limit, but empirically returns
occasional transient `400`s under rapid repeated calls from the same client (observed during
manual smoke testing, not during `pytest`, which is fully mocked). The graceful
`"error"`-key-instead-of-raising design in `fetch_world_bank_indicator` already handles this
correctly — nothing to fix, just don't be surprised by it if you hit the live API repeatedly
in quick succession. V4 (FRED) should use the same graceful-error pattern.

**Bug fixed after initial V3 ship:** `classify_question()` in `src/graph/nodes.py` only
caught `time_series` via fixed phrases (`TIME_SERIES_TERMS`, e.g. "over the past", "how
has") and `country_comparison` via 2+ country mentions or a comparison word. A single-country
data request with neither — e.g. "Get GDP growth for Germany from 2018 to 2023." — fell
through to `concept_explanation` and never reached `world_bank_lookup`, silently answering
from local RAG only. Fixed by adding two more signals: an imperative data-request verb
(`DATA_QUERY_VERBS` — "get", "show", "find", ...) combined with at least one country
mention, and an explicit year range (reusing `_detect_year_range`, now defined earlier in
the file so `classify_question` can call it too). `COUNTRY_NAMES` (nodes.py) and
`COUNTRY_CODES` (world_bank.py) also both gained Turkey, Italy, and Spain. If V4 (FRED)
introduces its own question-classification quirks, check whether they're really new FRED
logic or the same "conceptual-question default swallows a data-request question" shape as
this bug — it's an easy trap for keyword-based classifiers in general, not just
World-Bank-specific.

## How to work on a version

1. Explain the plan for that version in plain language before touching any files (rule 1).
2. Make the smallest change that accomplishes that version's goal (rule 2) — new files should follow the existing folder layout (`src/tools/`, `src/graph/`, `tests/`, etc.) rather than introducing a new structure.
3. Add or update tests for the new functionality (rule 9).
4. Run the test suite and a manual smoke test of the API.
5. Summarize what changed and give the owner exact commands to verify it (rule 10).

## Useful commands

```bash
# Activate the virtual environment
source .venv/bin/activate

# Run the API
uvicorn app.main:app --reload

# Try it
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is inflation?"}'

# Run the tests
pytest
```
