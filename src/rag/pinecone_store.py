"""Pinecone-backed vector store for the economics knowledge base.

`pinecone` is an optional dependency (see requirements-vector.txt) — like
src/rag/embeddings.py, it's imported lazily inside the functions that need
it, not at module level, so this module (and anything that imports it)
stays importable with just the base requirements.txt.

This only becomes the active retriever when VECTOR_BACKEND=pinecone (see
get_retriever() in src/rag/retriever.py). The default "keyword" backend,
and a "chroma" backend (not implemented yet), are both unaffected by
anything here.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.rag.chunking import load_and_chunk_documents
from src.rag.embeddings import LOCAL_EMBEDDING_DIMENSIONS, embed_texts, get_embedding
from src.rag.retriever import Document

# text-embedding-3-small produces 1536-dim vectors; text-embedding-3-large
# produces 3072. Used to size the Pinecone index correctly at creation time
# when EMBEDDING_PROVIDER=openai. See LOCAL_EMBEDDING_DIMENSIONS (384) for
# the "local" provider — getting this wrong means Pinecone creates an index
# in the wrong dimension and every upsert fails with a dimension mismatch.
EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
DEFAULT_EMBEDDING_DIMENSION = 1536

# The exact placeholder value shipped in .env.example.
PLACEHOLDER_PINECONE_API_KEY = "your_pinecone_api_key_here"


def _is_real_key(value: str | None) -> bool:
    return bool(value) and value.strip() not in {"", PLACEHOLDER_PINECONE_API_KEY}


def _embedding_dimension(settings: Any) -> int:
    """The vector dimension for whichever embedding provider/model is actually configured."""
    if settings.embedding_provider == "local":
        return LOCAL_EMBEDDING_DIMENSIONS
    return EMBEDDING_DIMENSIONS.get(settings.openai_embedding_model, DEFAULT_EMBEDDING_DIMENSION)


def _get_pinecone_client() -> Any:
    """Validate PINECONE_API_KEY and construct a Pinecone client.

    Raises ValueError immediately — before any import or network call — if
    PINECONE_API_KEY is missing, empty, or still the .env.example
    placeholder, matching the same convention as
    src/rag/embeddings.py's _get_openai_client().
    """
    settings = get_settings()
    if not _is_real_key(settings.pinecone_api_key):
        raise ValueError(
            "PINECONE_API_KEY is not configured. Add a real key to your .env file to use "
            "Pinecone vector search."
        )

    from pinecone import Pinecone  # Lazy import: pinecone is optional, see requirements-vector.txt.

    return Pinecone(api_key=settings.pinecone_api_key)


def create_pinecone_index_if_needed() -> dict | None:
    """Create the configured Pinecone index if it doesn't already exist.

    Returns None on success (the index already existed, or was just
    created). Returns a dict with a clear "error" key instead of raising —
    for a missing PINECONE_API_KEY or any Pinecone API failure — so callers
    can check `result is not None`, the same way world_bank.py/fred.py
    callers check `"error" in result`.
    """
    settings = get_settings()
    try:
        client = _get_pinecone_client()

        from pinecone import ServerlessSpec  # Lazy import, same reason as above.

        if not client.has_index(settings.pinecone_index_name):
            client.create_index(
                name=settings.pinecone_index_name,
                dimension=_embedding_dimension(settings),
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )
    except Exception as exc:
        return {"error": str(exc)}

    return None


def build_pinecone_index(docs_path: str | None = None) -> dict:
    """Load, chunk, embed, and upsert data/economic_docs into Pinecone.

    Returns {"upserted": N, "error": None} on success, or
    {"upserted": 0, "error": "..."} if PINECONE_API_KEY isn't configured,
    embedding fails (e.g. OPENAI_API_KEY isn't configured, for
    EMBEDDING_PROVIDER=openai), no documents were found, or a step fails.
    Never raises.
    """
    settings = get_settings()
    docs_path = docs_path or settings.sample_docs_path

    index_result = create_pinecone_index_if_needed()
    if index_result is not None:
        return {"upserted": 0, "error": index_result["error"]}

    chunks = load_and_chunk_documents(docs_path)
    if not chunks:
        return {"upserted": 0, "error": f"No markdown documents found under '{docs_path}'."}

    try:
        vector_values = embed_texts([chunk["text"] for chunk in chunks])
        client = _get_pinecone_client()
        index = client.Index(settings.pinecone_index_name)

        vectors = [
            {
                "id": chunk["id"],
                "values": values,
                # Pinecone metadata can't hold the vector itself, but it can
                # hold the chunk's text — stashing it here means a query
                # result carries its own source text back, with no separate
                # lookup needed.
                "metadata": {**chunk["metadata"], "text": chunk["text"]},
            }
            for chunk, values in zip(chunks, vector_values)
        ]
        index.upsert(vectors=vectors)
    except Exception as exc:
        return {"upserted": 0, "error": str(exc)}

    return {"upserted": len(vectors), "error": None}


def query_pinecone(query: str, top_k: int = 5) -> dict:
    """Embed `query` and return the top_k most similar chunks from Pinecone.

    Returns {"matches": [{"id", "text", "metadata", "score"}, ...], "error": None}
    on success, or {"matches": [], "error": "..."} if PINECONE_API_KEY isn't
    configured, embedding fails (e.g. OPENAI_API_KEY isn't configured, for
    EMBEDDING_PROVIDER=openai), or the query fails — never raises, matching
    the world_bank.py/fred.py graceful-error convention.
    """
    settings = get_settings()

    try:
        client = _get_pinecone_client()
        query_vector = get_embedding(query)
        index = client.Index(settings.pinecone_index_name)
        response = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
    except Exception as exc:
        return {"matches": [], "error": str(exc)}

    matches = []
    for match in response.matches:
        metadata = dict(match.metadata or {})
        text = metadata.pop("text", "")
        matches.append({"id": match.id, "text": text, "metadata": metadata, "score": match.score})

    return {"matches": matches, "error": None}


class PineconeRetriever:
    """Pinecone-backed retriever with the same .invoke() interface as SimpleMarkdownRetriever.

    Used by get_retriever() (src/rag/retriever.py) when VECTOR_BACKEND=pinecone.
    On any failure — a missing API key, an unbuilt index, a network error —
    invoke() returns a single Document whose text is the clear error
    message, rather than raising or silently returning nothing. That keeps
    the graph's retrieve_econ_docs()/grade_documents()/generate_answer()
    completely unchanged: the error just flows through as if it were
    "the most relevant document," and reaches the user in the final answer.
    """

    def __init__(self, top_k: int = 5):
        self.top_k = top_k

    def invoke(self, query: str) -> list[Document]:
        result = query_pinecone(query, top_k=self.top_k)

        if result["error"] is not None:
            return [
                Document(
                    page_content=f"Pinecone retrieval error: {result['error']}",
                    metadata={"source": "pinecone_error", "chunk": 0},
                )
            ]

        return [
            Document(page_content=match["text"], metadata=match["metadata"]) for match in result["matches"]
        ]
