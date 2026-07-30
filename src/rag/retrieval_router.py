"""Route document retrieval to the configured VECTOR_BACKEND.

retrieve_documents() is the single entry point src/graph/nodes.py uses for
retrieval — regardless of backend, it always returns a flat list of
{"source", "chunk", "preview", "score"} dicts, so nothing downstream needs
to know or care which backend actually answered the query. A backend
failure (a missing API key, an unimplemented backend, a network error)
produces a single result in that exact same shape, carrying the error
message in "preview" — never a different shape, and never a raised
exception.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.rag.chroma_store import query_chroma
from src.rag.pinecone_store import query_pinecone
from src.rag.retriever import SimpleMarkdownRetriever

PREVIEW_CHARS = 280


def _error_result(source_label: str, message: str) -> dict:
    """A single result representing a backend failure, in the exact same shape
    as a real match — the output format never changes shape between success
    and failure (see module docstring)."""
    return {"source": source_label, "chunk": 0, "preview": message, "score": None}


def _from_keyword_document(doc: Any) -> dict:
    return {
        "source": doc.metadata.get("source", "unknown"),
        "chunk": doc.metadata.get("chunk"),
        "preview": doc.page_content[:PREVIEW_CHARS].replace("\n", " "),
        "score": None,  # SimpleMarkdownRetriever has no comparable relevance score to expose.
    }


def _from_vector_match(match: dict) -> dict:
    """Shared normalizer for Pinecone/Chroma matches — both use the same
    {"id", "text", "metadata", "score"} shape (see src/rag/chunking.py's
    metadata and src/rag/pinecone_store.py's query_pinecone())."""
    metadata = match.get("metadata", {})
    text = match.get("text", "")
    return {
        "source": metadata.get("source", "unknown"),
        "chunk": metadata.get("chunk_id"),
        "preview": text[:PREVIEW_CHARS].replace("\n", " "),
        "score": match.get("score"),
    }


def retrieve_documents(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the top_k most relevant chunks for `query` from whichever
    backend VECTOR_BACKEND selects: "keyword" (default), "chroma", or
    "pinecone". Any other/unrecognized value falls back to "keyword",
    matching get_retriever()'s fallback in src/rag/retriever.py.

    Note: the keyword backend's effective top_k is capped at 5 regardless
    of what's passed here — that's an existing limit of
    SimpleMarkdownRetriever.invoke() itself, unchanged by this function.
    """
    settings = get_settings()
    backend = settings.vector_backend

    if backend == "pinecone":
        result = query_pinecone(query, top_k=top_k)
        if result["error"] is not None:
            return [_error_result("pinecone_error", result["error"])]
        return [_from_vector_match(match) for match in result["matches"]]

    if backend == "chroma":
        result = query_chroma(query, top_k=top_k)
        if result["error"] is not None:
            return [_error_result("chroma_error", result["error"])]
        return [_from_vector_match(match) for match in result["matches"]]

    retriever = SimpleMarkdownRetriever(settings.sample_docs_path)
    docs = retriever.invoke(query)[:top_k]
    return [_from_keyword_document(doc) for doc in docs]
