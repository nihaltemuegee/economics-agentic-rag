import pytest

from src.config import get_settings
from src.rag.retriever import SimpleMarkdownRetriever, get_retriever


def test_retriever_finds_relevant_chunk():
    retriever = SimpleMarkdownRetriever("data/economic_docs")
    results = retriever.invoke("What is inflation and how is it measured?")

    assert results, "Expected at least one retrieved chunk."
    assert any("inflation" in doc.page_content.lower() for doc in results)


def test_retriever_falls_back_when_no_terms_match():
    retriever = SimpleMarkdownRetriever("data/economic_docs")
    results = retriever.invoke("qwertyuiop asdfghjkl")

    assert results, "Expected a fallback list of documents even with no keyword overlap."


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """get_settings() is @lru_cache'd — see tests/test_embeddings.py for why this
    needs clearing before and after every test that touches VECTOR_BACKEND."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_get_retriever_defaults_to_keyword_retriever(monkeypatch):
    monkeypatch.delenv("VECTOR_BACKEND", raising=False)

    assert isinstance(get_retriever(), SimpleMarkdownRetriever)


def test_get_retriever_falls_back_to_keyword_for_chroma_not_implemented_yet(monkeypatch):
    """VECTOR_BACKEND=chroma has no retriever implementation yet — get_retriever()
    must keep falling back to keyword exactly as it always has, unchanged."""
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")

    assert isinstance(get_retriever(), SimpleMarkdownRetriever)


def test_get_retriever_returns_pinecone_retriever_when_configured(monkeypatch):
    from src.rag.pinecone_store import PineconeRetriever

    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")

    assert isinstance(get_retriever(), PineconeRetriever)
