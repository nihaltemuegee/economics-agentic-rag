import os
from functools import lru_cache

from pydantic import BaseModel


class Settings(BaseModel):
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    sample_docs_path: str = "data/economic_docs"

    # Vector search (optional). VECTOR_BACKEND selects the retriever:
    # "keyword" (default, no key needed) or "chroma"/"pinecone" (both need
    # OPENAI_API_KEY for embeddings — see src/rag/embeddings.py).
    embedding_provider: str = "openai"
    openai_embedding_model: str = "text-embedding-3-small"
    vector_backend: str = "keyword"


@lru_cache
def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        sample_docs_path=os.getenv("SAMPLE_DOCS_PATH", "data/economic_docs"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        vector_backend=os.getenv("VECTOR_BACKEND", "keyword"),
    )
