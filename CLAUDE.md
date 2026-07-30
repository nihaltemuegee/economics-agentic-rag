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
- [x] **V4** — FRED API tool
- [x] **V5** — Charts / time-series output
- [x] **V6** — Evaluation system
- [x] **V7** — GitHub-ready final project
- [x] **V8** — Vector-search foundation: chunking (`src/rag/chunking.py`) and OpenAI
      embedding calls + `VECTOR_BACKEND`/`EMBEDDING_PROVIDER` config validation
      (`src/rag/embeddings.py`). Not explicitly numbered "V8" when it was built —
      the user's own numbering jumped straight to "Version 9" for Pinecone, implying
      this work is what they consider V8. No retriever used any of this yet.
- [x] **V9** — Pinecone cloud vector search (`src/rag/pinecone_store.py`,
      `scripts/build_pinecone_index.py`), wired into `get_retriever()` behind
      `VECTOR_BACKEND=pinecone`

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

V4 is built and verified: `src/tools/fred.py` has `fetch_fred_series(series_id,
start_date=None, end_date=None)`, reading `FRED_API_KEY` from the environment via
`python-dotenv`, plus `CPIAUCSL`/`UNRATE`/`FEDFUNDS`/`GDP` constants. It follows the same
"dict with an `observations`/`data` list, or an `error` key on failure" shape as
`world_bank.py` — chosen for consistency with the established pattern rather than returning
a bare list, since the wrapper is what lets a missing API key, a network error, and "no data
in range" all surface as distinct, non-crashing outcomes. `FRED_API_KEY=your_fred_api_key_here`
was added to `.env.example`. Tests mock `requests.get` — no live network calls, and no real
key is available in this environment, but the graceful missing-key path was verified
directly (`fetch_fred_series` returns a clear `error` string, doesn't raise).

FRED is now wired into the agent graph (initially it wasn't — see the bug-fix note below).
`classify_question()` sets `query_type = "fred_time_series"` when the question mentions
"FRED", or names a FRED-native series (unemployment, CPI, federal funds rate, ...) alongside
a data-request verb with no other country mentioned. `_classify_route()` in `graph.py` routes
that (and, as a defensive backstop, any question containing the literal word "fred"
regardless of `query_type`) straight to the new `fred_lookup` node, skipping local retrieval
— same pattern as `econ_calculator`. Unlike `world_bank_lookup`'s `data_result` (a formatted
string), `fred_lookup`'s `data_result` is a dict — `{"source": "FRED", "series_id": ...,
"observations": [...]}` on success, or `{"source": "FRED", "error": ..., "series_id": ...}`
on any failure — so `state.py`'s `data_result` field and `app.py`'s `QuestionResponse.
data_result` were both widened from `str | None` to `Any`. `generate_answer()` has a new
`_format_data_result_for_answer()` helper so the human-readable `answer` text stays clean
regardless of which shape `data_result` is.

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

**Bug fixed after initial V4 ship:** exactly this trap recurred for FRED. "Get US
unemployment rate from FRED." fell through to `concept_explanation` (no country named, no
`TIME_SERIES_TERMS` phrase). Worse, "Get federal funds rate from FRED." and "Get US CPI from
FRED." were misclassified as `unknown` and blocked outright, because "federal funds rate"
and "CPI" weren't in `ECON_KEYWORDS` at all — so the gate that decides "is this
economics-related" rejected them before any FRED-specific logic could run. Fixed by: (1)
adding `"cpi"`, `"federal funds"`, `"fred"` to `ECON_KEYWORDS`; (2) checking for an explicit
"fred" mention *before* the `ECON_KEYWORDS` gate in `classify_question()`, not after, so
"Get US CPI from FRED" doesn't need to pass that gate at all; (3) adding a compound
`FRED_SERIES_TERMS` + data-verb + zero-country check after the gate, for FRED-flavored
questions that don't literally say "FRED" (e.g. a plain "Get US unemployment rate."). If V5
adds another live-data-shaped query type, check `ECON_KEYWORDS` contains every keyword the
new source's series/indicators are actually named with — don't assume the existing keyword
set is complete just because it worked for World Bank's indicator names.

**Bug fixed after FRED routing shipped:** `fetch_fred_series()` in `src/tools/fred.py` only
checked whether `FRED_API_KEY` was *missing*. With the literal placeholder from
`.env.example` (`FRED_API_KEY=your_fred_api_key_here`) still in place — the state right after
following the README's own setup instructions — the key looked "set" and the function went
ahead and called the live FRED API, which came back with a raw `400`. Fixed by adding
`PLACEHOLDER_API_KEY` in `fred.py` and checking `not api_key or api_key.strip() ==
PLACEHOLDER_API_KEY` before making any request, returning `{"series_id": ..., "error":
"FRED_API_KEY is not configured. Add a real key to your .env file.", "observations": []}`
for both cases. No changes were needed in `fred_lookup()` (`src/graph/nodes.py`) — it already
wraps whatever `fetch_fred_series` returns with `"source": "FRED"`, so the final API-facing
`data_result` automatically matches the required shape once the tool-level check was fixed.
World Bank has no equivalent placeholder-key trap since `world_bank.py` needs no API key at
all — this class of bug is FRED-specific (and would recur for any future source that ships a
placeholder default in `.env.example`).

V5 is built and verified: `src/tools/chart_utils.py` has `build_line_chart_payload(title,
x_values, y_values, y_label=None, source=None)`, returning `{"type": "line", "title": ...,
"x": [...], "y": [...], "y_label": ..., "source": ...}` — no plotting library, just a plain
JSON-ready dict. `world_bank_lookup` and `fred_lookup` (`src/graph/nodes.py`) both call it and
set a new `chart` field, added to `state.py` and `app.py`'s response model.

**Deliberate scope limit:** `build_line_chart_payload` only takes one x/y series, so `chart`
is only populated for a genuine single-series time series: a `time_series` question (single
World Bank country) or a `fred_time_series` question, each with 2+ data points. It stays
`None` for `country_comparison` (two countries — one line can't represent both fairly), a
single most-recent-value lookup (one point isn't a series), and any tool error including a
missing/placeholder `FRED_API_KEY` — satisfying "chart = null when data is unavailable"
without needing a special case, since the error branches in both lookup nodes never reach the
chart-building code at all. If a future version adds multi-series/country_comparison chart
support, it needs a new payload shape (a list of series, not flat `x`/`y`) — don't try to
force it into `build_line_chart_payload`'s single-series signature.

V6 is built and verified: `data/evaluation/eval_questions.json` has 15 examples across all 8
required categories (2 each for inflation/GDP-growth/unemployment concepts, World Bank, FRED,
calculation, and unsafe-prediction, plus 1 non-economics), and `evaluation/run_evaluation.py`
calls `build_graph().invoke(...)` directly — no HTTP server — printing total/passed/failed/
score and exiting `1` on any failure (for future CI use). `evaluate_one()` only checks an
expectation if the example actually specifies it (e.g. `expected_query_type` present),
matching "criteria... if expected" from the spec.

**Deliberate scope limit, and a testing tradeoff worth knowing about:** `run_evaluation.py`
calls the real graph, so its World Bank/FRED questions hit live APIs — this is what "call the
local agent function directly" implies, and it's confirmed working (15/15 passing against the
live World Bank API and this environment's placeholder FRED key, since the FRED eval
questions only check `query_type`/`blocked`, not `chart` or real data — see the eval JSON).
Because of that, this full pipeline is **not** part of the `pytest` suite, which the rest of
this project keeps network-free by mocking `requests.get` everywhere. Instead,
`tests/test_run_evaluation.py` unit-tests `evaluate_one()`'s scoring logic directly against a
stub graph object (`_StubGraph`, just an object with `.invoke()`), and separately validates
`eval_questions.json`'s structure (15 entries, required fields, category coverage) — so the
important logic (the scoring rules) is covered by fast tests, while the live end-to-end
behavior is verified by actually running the script, same as every other version's manual
smoke test. If you add new eval questions or checks, prefer extending
`test_run_evaluation.py`'s stub-based tests over trying to mock World Bank/FRED network calls
inside a `run_evaluation()` test — that's more setup for less signal than testing
`evaluate_one()` directly.

V7 is built and verified. `README.md` gained a "Features" section (renumbering every section
from 6 onward — all internal `(#N-slug)` anchors were updated to match, and verified against
the actual headers) plus a License section at the end; `LICENSE` (MIT, with `[Your Name]` as
a placeholder copyright holder — **the user needs to fill this in themselves**, since there's
no reliable way to know their real legal name); `.gitignore` was expanded from 6 lines to a
fuller standard-Python set (build artifacts, IDE folders, coverage/lint caches, multiple env
file patterns); `docs/project_summary.md` (plain-language overview, deliberately different
tone/audience from the README) and `docs/api_examples.md` (every example captured from a
real running server via `curl`, not hand-written, to guarantee accuracy) were added and
linked from the README.

**Verified no secrets are committed:** `/usr/local/bin/git ls-files | grep env` shows only
`.env.example` tracked, never `.env`; `git log --all -p | grep` across the full history found
no real-looking API key ever committed, only the `.env.example` placeholder; `git
check-ignore -v .env` confirms the current `.gitignore` actually matches it. Note:
`/usr/bin/git` (the Xcode Command Line Tools stub) is broken in this environment
(`xcrun: invalid active developer path`) — `/usr/local/bin/git` (Homebrew) is what actually
works here. If `git` commands fail with an xcrun error in a future session, try the
Homebrew path directly rather than assuming git itself is unavailable.

V8/V9 (vector search + Pinecone) are built and verified. Key structural decisions, in case a
future version (Chroma, or anything else touching retrieval) needs to follow the same shape:

- **`get_retriever()`** (`src/rag/retriever.py`) branches only on `settings.vector_backend ==
  "pinecone"`. Every other value — `"keyword"` (default), `"chroma"` (config-valid but no
  retriever exists), or anything unrecognized — falls back to `SimpleMarkdownRetriever`
  exactly as before. This was a deliberate choice when V9 shipped: before V9, `get_retriever()`
  ignored `vector_backend` entirely, so `VECTOR_BACKEND=chroma` already silently did nothing
  different from `"keyword"` — the fallback preserves that exact (accidental but load-bearing)
  behavior rather than "fixing" it into a hard error, since nothing asked for that and it would
  be a behavior change with no spec behind it.
- **Circular import, and how it's avoided**: `src/rag/pinecone_store.py` imports `Document`
  from `src/rag/retriever.py` (reusing the one canonical Document type across the whole `rag`
  package, rather than redefining it). That means `retriever.py` cannot import
  `pinecone_store.py` at module level — `get_retriever()` does `from src.rag.pinecone_store
  import PineconeRetriever` *inside* the function body, deferred until a request actually asks
  for it. If Chroma gets built the same way (a `ChromaRetriever` reusing `Document`), wire it
  into `get_retriever()` with the same lazy-import pattern.
- **Error surfacing without touching the graph**: `PineconeRetriever.invoke()` never raises and
  never returns an empty list on failure — it returns a single `Document` whose `page_content`
  *is* the clear error message (`metadata={"source": "pinecone_error", ...}`). That's what lets
  a missing `PINECONE_API_KEY` flow all the way through `retrieve_econ_docs()` →
  `grade_documents()` → `generate_answer()` and show up in the final `/ask` response's `answer`
  and `evidence`, with **zero changes to any of those three existing functions**. Verified live:
  server started with `VECTOR_BACKEND=pinecone` and no key configured, `/ask` returned 200 with
  the error text in both `answer` and `evidence[0].preview`, not a 500.
- **`query_pinecone()`/`build_pinecone_index()`/`create_pinecone_index_if_needed()`** all follow
  the world_bank.py/fred.py dict-with-`"error"`-key convention (never raise), same reasoning as
  `fred_lookup()`. The one exception is the private `_get_pinecone_client()` helper, which does
  raise `ValueError` — but every public function wraps its call in `try/except Exception`, so
  the raise never escapes past this module's public API.
- **Testing an optional dependency that happens to be installed here**: both `openai` (2.50.0)
  and `pinecone` (9.1.0) are actually installed in this `.venv`, but neither is in the base
  `requirements.txt` — only `requirements-vector.txt`. Tests that need to mock a real
  API call use `pytest.importorskip("pinecone")` (see `tests/test_pinecone_store.py`,
  `tests/test_embeddings.py`) so they'd skip, not fail, in an environment without the optional
  package — the missing-key tests, which are the actually-required behavior, run
  unconditionally either way, matching the pattern already established in V8.
- **README**: `embeddings.py` and `chunking.py` had never been documented at all before this
  version (an oversight from when they were built) — V9's README pass covers all three
  (`chunking.py`, `embeddings.py`, `pinecone_store.py`) together under one "Vector search
  (optional, opt-in)" bullet in Data sources, not just Pinecone in isolation, so a reader isn't
  confused by Pinecone referencing config/concepts that were never introduced.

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
