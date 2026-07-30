"""Embedding provider configuration, validation, and the embedding calls themselves.

Two providers, selected by EMBEDDING_PROVIDER:
  - "openai" (default) — OpenAI's embeddings API. Needs OPENAI_API_KEY and
    costs API credits per call.
  - "local" — a sentence-transformers model (all-MiniLM-L6-v2) running on
    this machine. No API key, no per-call cost, but the ~80MB model
    downloads from Hugging Face on first use, so it needs internet *once*.

`openai` and `sentence-transformers` are both optional dependencies (see
requirements-vector.txt) — each is imported lazily inside the function that
needs it, not at module level, so this module (and anything that imports
it) stays importable with just the base requirements.txt.

get_embedding()/embed_texts() are the provider-agnostic entry points
src/rag/pinecone_store.py and src/rag/chroma_store.py actually call — using
the same provider to embed a query that built the index is essential,
since OpenAI and local embeddings live in different vector spaces entirely
(different dimensions, different model). get_openai_embedding() and
get_local_embedding() remain directly callable too, for anything that
specifically wants one provider regardless of configuration.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings

VALID_VECTOR_BACKENDS = {"keyword", "chroma", "pinecone"}

# sentence-transformers model used for EMBEDDING_PROVIDER=local. Fixed output
# size of 384 dimensions — used by src/rag/pinecone_store.py to size the
# Pinecone index correctly when local embeddings are configured.
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LOCAL_EMBEDDING_DIMENSIONS = 384

# Loaded lazily, cached here so building/querying many chunks in a row
# doesn't reload the model from disk on every single call.
_local_model_cache: dict[str, Any] = {}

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


def _get_local_model() -> Any:
    """Load (and cache) the local sentence-transformers model.

    Downloads the model from Hugging Face on first use (needs internet
    once), then runs fully offline, free, and with no per-call network
    round trip from then on. Cached at module level so embedding many
    chunks in a row (e.g. building an index) doesn't reload the model from
    disk each time.

    Raises ValueError with an actionable message — not a raw ImportError —
    if sentence-transformers isn't installed, matching this project's
    "one clear message instead of a confusing error" convention.
    """
    if "model" not in _local_model_cache:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ValueError(
                "sentence-transformers is not installed. Install the optional vector-search "
                "dependencies to use EMBEDDING_PROVIDER=local: "
                "pip install -r requirements.txt -r requirements-vector.txt"
            ) from exc

        _local_model_cache["model"] = SentenceTransformer(LOCAL_EMBEDDING_MODEL)

    return _local_model_cache["model"]


def get_local_embedding(text: str) -> list[float]:
    """Embed a single string with the local sentence-transformers model.

    No API key, no network call after the model's first download. See
    _get_local_model() for what happens if sentence-transformers isn't
    installed.
    """
    model = _get_local_model()
    return model.encode(text).tolist()


def _embed_texts_local(texts: list[str]) -> list[list[float]]:
    model = _get_local_model()
    return [vector.tolist() for vector in model.encode(texts)]


def get_embedding(text: str) -> list[float]:
    """Embed a single string with whichever EMBEDDING_PROVIDER is configured.

    This is what src/rag/pinecone_store.py and src/rag/chroma_store.py call
    to embed a *query* — using the same provider that built the index is
    essential, since OpenAI and local embeddings are different vector
    spaces (different dimensions, different model). Mixing them doesn't
    raise an error on its own; it just returns meaningless similarity
    scores, or a dimension-mismatch error from Pinecone/Chroma.
    """
    settings = get_settings()
    if settings.embedding_provider == "local":
        return get_local_embedding(text)
    return get_openai_embedding(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings with whichever EMBEDDING_PROVIDER is configured.

    Returns embeddings in the same order as `texts`. An empty list returns
    an empty list immediately, without checking any configuration at all —
    no embedding call is needed for zero texts.

    For "openai" (the default), this is a single batched API call, and
    raises ValueError under the same missing-API-key condition as
    get_openai_embedding(). For "local", there's no key to check — the
    only way this fails is if sentence-transformers isn't installed (see
    _get_local_model()) or the model can't be downloaded.
    """
    if not texts:
        return []

    settings = get_settings()
    if settings.embedding_provider == "local":
        return _embed_texts_local(texts)

    client, model = _get_openai_client()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]
