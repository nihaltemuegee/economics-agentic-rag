import os
from functools import lru_cache

from pydantic import BaseModel


class Settings(BaseModel):
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    sample_docs_path: str = "data/economic_docs"

    # LLM answer generation (optional). LLM_PROVIDER selects the model
    # generate_answer() (src/graph/nodes.py) uses to write the final answer:
    #   "openai" (default) — needs OPENAI_API_KEY and a funded account.
    #   "local" — a model served by Ollama running on this machine. No API
    #     key, no per-call cost, but needs macOS 14+ (or Linux/Windows) and
    #     enough local compute to run a model — not an option on older Macs.
    #   "groq" — Groq's free-tier cloud API (console.groq.com). No local
    #     compute needed, no credit card required for the free tier.
    # Either way, generate_answer() falls back to a template-based answer on
    # any failure.
    llm_provider: str = "openai"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"

    # Vector search (optional). VECTOR_BACKEND selects the retriever:
    # "keyword" (default, no key needed) or "chroma"/"pinecone" (both need
    # OPENAI_API_KEY for embeddings — see src/rag/embeddings.py).
    embedding_provider: str = "openai"
    openai_embedding_model: str = "text-embedding-3-small"
    vector_backend: str = "keyword"

    # Pinecone (optional, only used when vector_backend == "pinecone" — see
    # src/rag/pinecone_store.py).
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "economics-agentic-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Chroma (optional, only used when vector_backend == "chroma" — see
    # src/rag/chroma_store.py). Unlike Pinecone, Chroma needs no API key —
    # it's a local, on-disk index persisted under chroma_persist_dir.
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "economics-agentic-rag"


@lru_cache
def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        sample_docs_path=os.getenv("SAMPLE_DOCS_PATH", "data/economic_docs"),
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        vector_backend=os.getenv("VECTOR_BACKEND", "keyword"),
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", "economics-agentic-rag"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "economics-agentic-rag"),
    )
