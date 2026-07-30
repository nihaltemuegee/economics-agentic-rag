"""Embedding provider configuration, validation, and the OpenAI embedding calls.

`openai` is an optional dependency (see requirements-vector.txt) — it's
imported lazily inside the functions that need it, not at module level, so
this module (and anything that imports it) stays importable with just the
base requirements.txt. The keyword retriever in src/rag/retriever.py doesn't
call any of this yet; that comes with the Chroma/Pinecone retriever
implementations.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings

VALID_VECTOR_BACKENDS = {"keyword", "chroma", "pinecone"}

# The exact placeholder value shipped in .env.example — if this is still in
# place, the key was never actually configured. Same convention as
# src/tools/fred.py's PLACEHOLDER_API_KEY.
PLACEHOLDER_OPENAI_API_KEY = "your_openai_api_key_here"


def _is_real_key(value: str | None) -> bool:
    return bool(value) and value.strip() not in {"", PLACEHOLDER_OPENAI_API_KEY}


def validate_vector_backend_config() -> dict | None:
    """Check that the configured VECTOR_BACKEND has what it needs to run.

    Returns None if configuration is valid. The default "keyword" backend
    always validates cleanly — it needs no API key at all, since only
    "chroma" and "pinecone" require turning text into embeddings.

    Returns a dict with a clear "error" key if:
      - VECTOR_BACKEND isn't one of "keyword", "chroma", "pinecone", or
      - VECTOR_BACKEND is "chroma"/"pinecone", the embedding provider is
        "openai" (the only one supported so far), and OPENAI_API_KEY is
        missing, empty, or still the .env.example placeholder value.

    Never raises — callers can check `result is not None` the same way
    world_bank.py/fred.py callers check `"error" in result`.
    """
    settings = get_settings()

    if settings.vector_backend not in VALID_VECTOR_BACKENDS:
        return {
            "error": (
                f"Invalid VECTOR_BACKEND '{settings.vector_backend}'. "
                f"Must be one of: {', '.join(sorted(VALID_VECTOR_BACKENDS))}."
            )
        }

    if settings.vector_backend == "keyword":
        return None

    # "chroma" and "pinecone" both need an embedding model to turn documents
    # and queries into vectors before either one can do a similarity search.
    if settings.embedding_provider == "openai" and not _is_real_key(settings.openai_api_key):
        return {
            "error": (
                f"VECTOR_BACKEND is '{settings.vector_backend}', which requires OpenAI "
                f"embeddings, but OPENAI_API_KEY is not configured. Add a real key to "
                f"your .env file."
            )
        }

    return None


def _get_openai_client() -> tuple[Any, str]:
    """Validate OPENAI_API_KEY and construct an OpenAI client.

    Raises ValueError immediately — before any import or network call — if
    OPENAI_API_KEY is missing, empty, or still the .env.example placeholder,
    so callers get one clear, actionable message instead of a confusing
    error from deep inside the OpenAI client (bad auth, connection refused
    with a nonsense key, etc).
    """
    settings = get_settings()
    if not _is_real_key(settings.openai_api_key):
        raise ValueError(
            "OPENAI_API_KEY is not configured. Add a real key to your .env file to use "
            "OpenAI embeddings."
        )

    from openai import OpenAI  # Lazy import: openai is optional, see requirements-vector.txt.

    return OpenAI(api_key=settings.openai_api_key), settings.openai_embedding_model


def get_openai_embedding(text: str) -> list[float]:
    """Embed a single string with the configured OpenAI embedding model.

    Uses OPENAI_API_KEY and OPENAI_EMBEDDING_MODEL from the environment (see
    src/config.py), defaulting to "text-embedding-3-small" if
    OPENAI_EMBEDDING_MODEL isn't set. Raises ValueError if OPENAI_API_KEY
    isn't configured — see _get_openai_client().
    """
    client, model = _get_openai_client()
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings in a single OpenAI API call.

    Returns embeddings in the same order as `texts`. An empty list returns
    an empty list immediately, without checking for an API key at all — no
    embedding call is needed for zero texts. Otherwise raises ValueError
    under the same missing-API-key condition as get_openai_embedding.
    """
    if not texts:
        return []

    client, model = _get_openai_client()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]
