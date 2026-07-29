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

V1–V3 are built and verified (`pytest` passes, `/health` and `/ask` work end to end). V4–V7 are not started.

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
