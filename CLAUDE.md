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
      `VECTOR_BACKEND=pinecone`. Superseded by V10 below — the graph no longer calls
      `get_retriever()` at all, though it still exists and still works.
- [x] **V10** — Retrieval backend router (`src/rag/retrieval_router.py`) — the graph
      (`src/graph/nodes.py`) now calls `retrieve_documents()` instead of any
      retriever directly, so `VECTOR_BACKEND` selection and the "keep the output
      shape identical across backends" contract live in exactly one place.
- [x] **V11** — Retrieval comparison evaluation (`evaluation/compare_retrievers.py`,
      `evaluation/retrieval_eval_questions.json`) — a separate, smaller eval from V6's
      agent-level one, scoring retrieval quality specifically (`top_1_source_match`,
      `top_3_source_match`, `avg_relevant_results`) across whichever backends are
      actually available.
- [x] **"V8 completion"** — the user later reported "Version 8 is incomplete" when
      `python scripts/build_chroma_index.py` didn't exist. `src/rag/chroma_store.py` was
      genuinely still just the "not implemented" stub from V10 at that point — this filled
      it in for real: `build_chroma_index()`, `query_chroma()`, `scripts/build_chroma_index.py`,
      plus `chroma_persist_dir`/`chroma_collection_name` config. Chroma is now on equal footing
      with Pinecone (V9).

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

V10 is built and verified. `query_chroma` didn't exist before this version — flagged clearly
before building anything, then resolved with a minimal stub (`src/rag/chroma_store.py`) that
always returns `{"matches": [], "error": "VECTOR_BACKEND=chroma is not implemented yet..."}`,
matching `query_pinecone()`'s shape so `retrieval_router.py` can treat both identically. This
is a **positive behavior change** worth knowing about: before V10, `VECTOR_BACKEND=chroma`
silently fell back to keyword retrieval via `get_retriever()`, with no indication anything was
different. After V10, since the graph calls `retrieve_documents()` instead, `chroma` now
surfaces a clear "not implemented" error in `answer`/`evidence` — verified live. `get_retriever()`
itself is untouched and still falls back silently for `"chroma"`; it's just no longer what the
graph calls.

**The output-format requirement forced a design decision worth knowing about**: the router's
required shape (`{"source", "chunk", "preview", "score"}`) only carries truncated preview text,
but `grade_documents()`/`generate_answer()` need full text to ground the actual answer. Rather
than rewrite those two functions, `retrieve_econ_docs()` reconstructs lightweight `Document`
objects from the router's output (`page_content = preview`), so both functions work completely
unchanged. This is lossy in principle (truncated to 280 chars vs. full chunk text) but the
project's actual `data/economic_docs/*.md` chunks are only 142-320 chars each (see V8's chunking
sanity-check), so in practice almost nothing is lost — flagged as a real tradeoff, not hidden,
in case a future larger document set makes the truncation actually matter. `grade_documents()`
was also updated to carry `"score"` through its re-filtering step (via `Document.metadata`),
since it independently rebuilds the evidence list and would otherwise silently drop the field
`retrieve_econ_docs()` just added.

`get_retriever()` (`src/rag/retriever.py`) is no longer called anywhere in `src/graph/` — it's
still tested (`tests/test_retriever.py`) and still a valid, correct utility for anyone wanting
the `Document`/`.invoke()` object interface rather than flat dicts, but it's not "the" retrieval
path for the live API anymore. Don't delete it without checking `tests/test_retriever.py` and
`src/rag/pinecone_store.py`'s docstring references first.

V11 is built and verified. `evaluate_backend()`/`run_comparison()` in
`evaluation/compare_retrievers.py` call `retrieve_documents()` once per
(backend, question) pair, temporarily forcing `VECTOR_BACKEND` via `os.environ` +
`get_settings.cache_clear()` for the duration of each call (restored immediately after,
in a `finally` block) — this reuses V10's router as the single source of truth for
retrieval, rather than duplicating per-backend query logic in the eval script.

**"If available" is implemented via the router's own error convention, not separate
per-backend checks.** A backend counts as unavailable only if *every one* of the 10
questions comes back as that backend's single-item error shape
(`str(result[0]["source"]).endswith("_error")` — see `_is_backend_error()`); it's then
skipped from the printed table entirely rather than shown as a meaningless all-zero row.
Right now this means Chroma is *always* skipped (the stub in `src/rag/chroma_store.py`
errors unconditionally) and Pinecone is skipped unless a real `PINECONE_API_KEY` is
configured and `scripts/build_pinecone_index.py` has actually been run — verified live in
this environment, where both are skipped and only `keyword` appears in the table. A
backend that fails on only *some* questions (a transient network blip, say) still gets
scored on the rest — those individual failed questions are excluded from its average
rather than counted as a wrong-retrieval zero, since "couldn't retrieve" and "retrieved
the wrong thing" are different failure modes and conflating them would understate a
backend that's mostly working.

**The keyword backend's real 70%/100%/2.50 result (top-1/top-3/avg-relevant, from the
10 `evaluation/retrieval_eval_questions.json` questions) is a genuine finding, not a
tuning target or an eval bug** — verified by hand which 3 questions miss top-1 and why
(e.g. "How are unemployment and inflation related?" ranks `supply_and_demand.md` first).
Don't "fix" the keyword retriever's ranking to chase a higher score here; the whole point
of this comparison is to honestly expose where keyword-overlap falls short, motivating
Pinecone/Chroma as the actual fix. If a future version tunes `SimpleMarkdownRetriever`'s
scoring, re-run `compare_retrievers.py` to confirm it actually helped rather than assuming.

Tests (`tests/test_compare_retrievers.py`) mock `_retrieve_with_backend` directly rather
than going through real `VECTOR_BACKEND` env manipulation + settings-cache juggling —
same reasoning as V6's `evaluate_one()` tests: the scoring/skip logic is what's actually
worth unit-testing fast and deterministically, while the live env-switching mechanism was
verified by hand (`python evaluation/compare_retrievers.py`), not re-tested at the unit
level.

**Chroma implementation (completing V8's stub) is built and verified.** Mirrors
`pinecone_store.py`'s design exactly: `build_chroma_index(docs_path=None, on_progress=None)`
and `query_chroma(query, top_k=5)`, both returning the same `{"error": ...}`-on-failure /
real-data-on-success shape. Key differences from Pinecone, both deliberate:

- **No API key of its own.** Chroma is a local, on-disk index (`chromadb.PersistentClient`,
  persisted at `CHROMA_PERSIST_DIR`, default `data/chroma_db`, gitignored) — only
  `OPENAI_API_KEY` is needed, for embeddings. `create_pinecone_index_if_needed()`'s
  equivalent check doesn't exist for Chroma at all; `_get_chroma_collection()` just opens
  or creates the collection directly, no separate "does the index exist" step needed.
- **`on_progress` callback**, not print statements baked into the store module. The 4
  requested progress messages (loading documents, creating chunks, creating embeddings,
  storing in Chroma) are reported via an optional callback `build_chroma_index()` calls at
  each real step, defaulting to a no-op — `scripts/build_chroma_index.py` passes `print`.
  This keeps `chroma_store.py` itself silent when called from tests or other code, while
  still giving the CLI script genuine (not faked/instant) progress output. "Loading
  documents" and "creating chunks" are printed back-to-back around one
  `load_and_chunk_documents()` call, since that function does both in one step — chunking.py
  wasn't split into two functions just for this, since that would be a bigger, riskier
  change to already-tested V8 code for a cosmetic script-output reason.
- **Collection uses `metadata={"hnsw:space": "cosine"}`** to match Pinecone's `metric="cosine"`
  index — so both backends compare OpenAI embeddings the same way. Chroma's `query()` returns
  *distance* (lower = more similar), the opposite direction from Pinecone's *similarity*
  (higher = more similar) — passed through as-is into `"score"`, documented clearly in
  `query_chroma()`'s docstring since nothing currently compares scores numerically across
  backends (only ranks within one backend's own result list), but it would matter the moment
  something did.

**A real, separate bug found and fixed while investigating this**: none of
`scripts/build_pinecone_index.py`, `evaluation/run_evaluation.py`, or
`evaluation/compare_retrievers.py` ever called `load_dotenv()` — only `src/tools/fred.py` and
`app/main.py` do. `run_evaluation.py` "accidentally" worked anyway because importing the graph
transitively imports `fred.py`, triggering its module-level `load_dotenv()` as a side effect;
`compare_retrievers.py`'s import chain (`retrieval_router` → `chroma_store`/`pinecone_store`/
`retriever`) never touches `fred.py`, so it had **no** working `.env` loading at all — a real,
latent bug that would silently ignore a correctly-configured `.env` for anyone running it
standalone. Fixed by adding `load_dotenv()` to all three scripts' own entry points (plus the
new `build_chroma_index.py`), not to `pinecone_store.py`/`chroma_store.py`/`config.py`
themselves — deliberately, since the user said "do not change Pinecone" for this task, and
adding `load_dotenv()` to a script's bootstrap is not a change to Pinecone's behavior, only to
how its script loads config. Flagged this clearly before doing it rather than silently
touching files beyond what was asked.

**A real `OPENAI_API_KEY` appeared in `.env` between sessions** (previously always blank).
Treat it as sensitive — never print `settings.openai_api_key` or otherwise echo it. It also
means tests/scripts that don't explicitly mock `embed_texts`/`get_openai_embedding` will now
attempt *real* OpenAI network calls instead of failing fast on "key not configured" — this
surfaced as a live test failure (`test_chroma_backend_returns_clear_not_implemented_error`,
since deleted/replaced) that hit a real `429 insufficient_quota` error instead of the expected
stub text. If a future test in this repo starts making unexpected network calls, check
whether it was written assuming a key would always be absent.

**Local embedding provider added (post-V11), triggered by a real `429 insufficient_quota`
error while building the Chroma index** — the `OPENAI_API_KEY` present in `.env` (see above)
belongs to an account with no available credits. Rather than requiring a funded OpenAI
account just to try vector search, `EMBEDDING_PROVIDER` (`openai`/`local`) now selects between
OpenAI's embeddings API and a local `sentence-transformers` model (`all-MiniLM-L6-v2`, 384
dimensions), added to `requirements-vector.txt`.

`src/rag/embeddings.py` grew a provider-agnostic `get_embedding(text)`/`embed_texts(texts)`
pair that dispatches on `settings.embedding_provider`, sitting alongside (not replacing) the
provider-specific `get_openai_embedding()`/`get_local_embedding()`. `pinecone_store.py` and
`chroma_store.py` were both switched from calling `get_openai_embedding()` directly to calling
`get_embedding()`, so `VECTOR_BACKEND=chroma`/`pinecone` now works with whichever provider is
configured, without either store module needing to know which one that is. The local model is
lazily imported and cached in a module-level dict (`_local_model_cache`) so
`sentence-transformers` stays a true optional dependency and the model loads from disk only
once per process.

**The critical correctness fix: Pinecone index dimension must follow the embedding provider,
not just the OpenAI model.** `_embedding_dimension()` used to take `settings.openai_embedding_model`
and look up 1536/3072 accordingly; it now takes the whole `settings` object and checks
`embedding_provider` first, returning 384 for `local` before ever consulting the OpenAI model
lookup. Missing this would size a Pinecone index for 1536-dim vectors while actually upserting
384-dim local embeddings — not a graceful error, a hard dimension-mismatch failure on every
upsert. Caught by tracing the full call chain before any user hit it, not from a bug report;
`test_create_index_local_embedding_provider_uses_384_dimensions` in
`tests/test_pinecone_store.py` locks this in.

**Two bugs found while testing this, both about `.env`/settings leaking into places that
assume a clean baseline:**

- `scripts/build_chroma_index.py` needed its own `load_dotenv()` call added, same root cause
  as the pre-existing bug documented above for the other scripts — it wasn't in the original
  list of three fixed then because it didn't exist yet at the time.
- The developer's own real `.env` has `EMBEDDING_PROVIDER=local` set (to work around the
  quota issue), and since `src/tools/fred.py`'s module-level `load_dotenv()` loads it
  transitively into *any* test that imports the graph, `EMBEDDING_PROVIDER=local` was ambient
  in the test process — silently overriding tests that assumed the OpenAI path
  (`test_build_chroma_index_missing_openai_key_returns_clear_error` and others started failing
  with "sentence-transformers is not installed" instead of the expected `OPENAI_API_KEY`
  message). Fixed by having the autouse `_clear_settings_cache` fixture in
  `tests/test_embeddings.py`, `tests/test_pinecone_store.py`, and `tests/test_chroma_store.py`
  explicitly `monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")` as a pinned baseline, rather
  than relying on whatever happens to be in the developer's `.env`. **General lesson for this
  repo: any test file whose behavior branches on a `.env`-configurable setting must pin that
  setting explicitly in its own fixture** — don't assume `.env.example`'s default is what's
  actually in `.env` during a test run.

Tests: `tests/test_embeddings.py` covers `get_embedding()`/`embed_texts()` dispatch for both
providers, local-model caching, and the "package not installed" error path
(`pytest.importorskip("sentence_transformers")` guards the success-path tests; the "not
installed" test runs unconditionally in this environment, where the package genuinely isn't
installed). `tests/test_pinecone_store.py` and `tests/test_chroma_store.py` got their
`get_openai_embedding` patch targets updated to `get_embedding` (the function actually called
now) plus new tests for provider-aware dimension sizing and progress messages. 163 passed, 3
skipped (sentence-transformers not installed here) as of this task.

**Local LLM provider added (post-V11), the same root cause as the local embedding provider
above.** The real `OPENAI_API_KEY` in `.env` has no quota — confirmed live that
`generate_answer()` (`src/graph/nodes.py`) was silently hitting a `429 insufficient_quota` on
every call and falling back to the template answer, not just the embeddings path. Rather than
require a funded OpenAI account just to see an LLM-written answer, `LLM_PROVIDER`
(`openai`/`local`) now selects between OpenAI's chat API and a model served by a local
[Ollama](https://ollama.com) install, mirroring `EMBEDDING_PROVIDER`'s exact shape in
`src/config.py` (default `openai`, so existing behavior is unchanged unless a user opts in).

`generate_answer()` now builds the prompt once, then dispatches on `settings.llm_provider`
before the existing OpenAI branch, instead of being gated solely by
`os.getenv("OPENAI_API_KEY")` as before. The new `_call_ollama(prompt, model, base_url)`
helper is a plain `requests.post` to Ollama's local `/api/generate` endpoint — deliberately
**no new pip dependency** (no `langchain-ollama`, no `ollama` package), consistent with
`world_bank.py`/`fred.py`'s "just use `requests`" convention; `requirements-llm.txt` was
updated to clarify `langchain-openai` is only needed for `LLM_PROVIDER=openai`. The local path
keeps the exact same contract the OpenAI path already had: raise on any failure, and let
`generate_answer()`'s existing `except Exception` catch it and fall back to the template
answer with a clear `Note:` explaining what happened (never a 500).

**Ollama itself isn't installed in this dev environment**, so the local path was verified via
`tests/test_generate_answer.py` mocking `requests.post` (a successful call, a connection
refused, and a malformed response missing the `"response"` key), not a live call — flagged
clearly, same as this repo's existing pattern for other optional integrations tested without
their real backend available. A real end-to-end check needs `ollama pull llama3.2` (or any
model, with `OLLAMA_MODEL` set to match) and `LLM_PROVIDER=local` in `.env`. The test file
uses the same autouse `_clear_settings_cache` fixture pattern as `tests/test_retriever.py`/
`tests/test_embeddings.py`, since `llm_provider` is now another env-driven setting read
through the cached `get_settings()`. 165 passed, 11 skipped (sentence-transformers not
installed here) as of this task, including the 4 new tests.

**Groq LLM provider added, immediately after the local (Ollama) provider above.** The
developer's actual machine is a 2015 MacBook Air that cannot officially update past its
current macOS version, and current Ollama requires macOS 14+ — verified via web search
(not assumed) before building anything, since the whole point of the local-provider work
was to give this developer a working free option. `LLM_PROVIDER` gained a third value,
`"groq"`, alongside `"openai"`/`"local"` in `src/config.py`, using
[Groq](https://console.groq.com)'s free-tier, OpenAI-compatible chat API
(`https://api.groq.com/openai/v1/chat/completions`) — confirmed via web search to require
no credit card for the free tier (30 req/min, 6,000 tokens/min, 14,400 req/day). Unlike
Ollama, Groq's inference runs in their cloud, so this option needs no local compute at
all and works on any machine that can make an HTTPS request.

**Model choice**: `GROQ_MODEL` defaults to `openai/gpt-oss-20b` — chosen over
`llama-3.1-8b-instant` after search results disagreed about whether the latter was already
deprecated; `openai/gpt-oss-20b` was confirmed current and fast (~1000 tokens/sec) via a
direct fetch of Groq's own docs page, and is documented as the recommended fast/cheap
replacement. Since Groq's model lineup changes fairly often, this is env-var-overridable
and the .env.example comment points at `console.groq.com/docs/models` as the live source of
truth rather than hardcoding a list that will go stale.

**Implementation mirrors `_call_ollama()` exactly, both in shape and in the "no new
dependency" principle**: `_call_groq()` (`src/graph/nodes.py`) is a plain `requests.post`
with a Bearer token header — no `groq` SDK, no `langchain-groq`. It also reuses the
`PLACEHOLDER_*_API_KEY` convention from `fred.py`/`embeddings.py`: a `.env.example`
placeholder value is treated the same as a missing key, raising a clear `ValueError` before
any network call rather than letting a placeholder reach the live API and come back as a
confusing 401. `generate_answer()`'s provider dispatch became a third `elif` branch,
checked before the existing OpenAI branch, keeping every existing branch's behavior
byte-for-byte unchanged.

Tests (`tests/test_generate_answer.py`, now 8 total) added four Groq cases mirroring the
Ollama ones: a successful call (asserting the URL, auth header, model, and message shape),
a missing-key fallback, a placeholder-key fallback, and a network-failure fallback — all
mocking `requests.post`, consistent with this repo's established pattern for external APIs.
169 passed, 11 skipped (sentence-transformers not installed here) as of this task.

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
