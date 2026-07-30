"""Chroma vector store for the economics knowledge base.

`chromadb` is an optional dependency (see requirements-vector.txt) — like
src/rag/embeddings.py and src/rag/pinecone_store.py, it's imported lazily
inside the functions that need it, not at module level, so this module
(and anything that imports it) stays importable with just the base
requirements.txt.

This only becomes the active retriever when VECTOR_BACKEND=chroma (see
src/rag/retrieval_router.py). Unlike Pinecone, Chroma needs no API key or
cloud account of its own — it's a local, on-disk index persisted under
CHROMA_PERSIST_DIR (default "data/chroma_db"). Embedding still needs either
an OPENAI_API_KEY (EMBEDDING_PROVIDER=openai, the default) or nothing at
all (EMBEDDING_PROVIDER=local — see src/rag/embeddings.py), so Chroma with
local embeddings needs no API key whatsoever, only a one-time model
download.
"""

from __future__ import annotations

from typing import Any, Callable

from src.config import get_settings
from src.rag.chunking import load_and_chunk_documents
from src.rag.embeddings import embed_texts, get_embedding


def _get_chroma_collection() -> Any:
    """Construct (or open) the local, persisted Chroma collection.

    No API key needed for Chroma itself — it's a local on-disk index, not
    a cloud service. Raises whatever chromadb itself raises on failure;
    callers wrap this in try/except, same convention as
    src/rag/pinecone_store.py's _get_pinecone_client().
    """
    settings = get_settings()

    import chromadb  # Lazy import: chromadb is optional, see requirements-vector.txt.

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    # Cosine distance matches the metric Pinecone's index uses (see
    # src/rag/pinecone_store.py's create_pinecone_index_if_needed()), so
    # both backends compare embeddings in the same way.
    return client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def build_chroma_index(
    docs_path: str | None = None, on_progress: Callable[[str], None] | None = None
) -> dict:
    """Load, chunk, embed, and upsert data/economic_docs into Chroma.

    Returns {"upserted": N, "error": None} on success, or
    {"upserted": 0, "error": "..."} if embedding fails (e.g. OPENAI_API_KEY
    isn't configured, for EMBEDDING_PROVIDER=openai), no documents were
    found, or a step fails. Never raises.

    `on_progress`, if given, is called with a short status string before
    each real step — used by scripts/build_chroma_index.py for progress
    output. Defaults to doing nothing, so calling this from tests or other
    code doesn't print anything unless asked to.
    """

    def _report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    settings = get_settings()
    docs_path = docs_path or settings.sample_docs_path

    _report("Loading documents...")
    _report("Creating chunks...")
    chunks = load_and_chunk_documents(docs_path)
    if not chunks:
        return {"upserted": 0, "error": f"No markdown documents found under '{docs_path}'."}

    try:
        _report(f"Creating embeddings (provider: {settings.embedding_provider})...")
        vector_values = embed_texts([chunk["text"] for chunk in chunks])

        _report("Storing in Chroma...")
        collection = _get_chroma_collection()
        collection.upsert(
            ids=[chunk["id"] for chunk in chunks],
            embeddings=vector_values,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[chunk["metadata"] for chunk in chunks],
        )
    except Exception as exc:
        return {"upserted": 0, "error": str(exc)}

    return {"upserted": len(chunks), "error": None}


def query_chroma(query: str, top_k: int = 5) -> dict:
    """Embed `query` and return the top_k most similar chunks from Chroma.

    Returns {"matches": [{"id", "text", "metadata", "score"}, ...], "error": None}
    on success, or {"matches": [], "error": "..."} if embedding fails (e.g.
    OPENAI_API_KEY isn't configured, for EMBEDDING_PROVIDER=openai), the
    collection is empty, or the query fails — never raises, matching the
    world_bank.py/fred.py/pinecone_store.py graceful-error convention.

    Note: "score" here is Chroma's cosine *distance* (lower = more
    similar) — the opposite direction from query_pinecone()'s cosine
    *similarity* (higher = more similar). Nothing in this project compares
    scores numerically across backends today (retrieval_router.py only
    passes "score" through), but it matters if you ever do.
    """
    try:
        query_vector = get_embedding(query)
        collection = _get_chroma_collection()
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        return {"matches": [], "error": str(exc)}

    ids = result["ids"][0] if result.get("ids") else []
    documents = result["documents"][0] if result.get("documents") else []
    metadatas = result["metadatas"][0] if result.get("metadatas") else []
    distances = result["distances"][0] if result.get("distances") else []

    if not ids:
        return {"matches": [], "error": "No results found in the Chroma collection — has it been built yet?"}

    matches = [
        {"id": id_, "text": text, "metadata": dict(metadata or {}), "score": distance}
        for id_, text, metadata, distance in zip(ids, documents, metadatas, distances)
    ]

    return {"matches": matches, "error": None}
