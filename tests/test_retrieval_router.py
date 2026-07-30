from unittest.mock import MagicMock, patch

import pytest

from src.config import get_settings
from src.rag.retrieval_router import retrieve_documents

RESULT_KEYS = {"source", "chunk", "preview", "score"}


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """get_settings() is @lru_cache'd — see tests/test_embeddings.py for why this
    needs clearing before and after every test that touches VECTOR_BACKEND."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_keyword_backend_is_the_default(monkeypatch):
    monkeypatch.delenv("VECTOR_BACKEND", raising=False)

    results = retrieve_documents("What is inflation?")

    assert results, "Expected at least one result from the real keyword retriever."
    for result in results:
        assert set(result.keys()) == RESULT_KEYS
        assert result["score"] is None  # keyword backend has no comparable score


def test_keyword_backend_finds_relevant_content():
    results = retrieve_documents("What is inflation and how is it measured?")

    assert any("inflation" in r["preview"].lower() for r in results)


def test_unrecognized_backend_falls_back_to_keyword(monkeypatch):
    """Same fallback philosophy as get_retriever(): an invalid value behaves like
    the default, not an error — that's an existing, unchanged behavior."""
    monkeypatch.setenv("VECTOR_BACKEND", "faiss")

    results = retrieve_documents("What is inflation?")

    assert results
    assert all(set(r.keys()) == RESULT_KEYS for r in results)


def test_chroma_backend_success_is_normalized_to_shared_shape(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")

    fake_result = {
        "matches": [
            {
                "id": "inflation.md::0",
                "text": "Inflation is the rate at which prices rise over time.",
                "metadata": {"source": "inflation.md", "chunk_id": 0, "title": "Inflation"},
                "score": 0.12,
            }
        ],
        "error": None,
    }

    with patch("src.rag.retrieval_router.query_chroma", return_value=fake_result) as mock_query:
        results = retrieve_documents("What is inflation?", top_k=3)

    mock_query.assert_called_once_with("What is inflation?", top_k=3)
    assert results == [
        {
            "source": "inflation.md",
            "chunk": 0,
            "preview": "Inflation is the rate at which prices rise over time.",
            "score": 0.12,
        }
    ]


def test_chroma_backend_passes_through_query_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")

    fake_result = {"matches": [], "error": "OPENAI_API_KEY is not configured. Add a real key to your .env file."}

    with patch("src.rag.retrieval_router.query_chroma", return_value=fake_result):
        results = retrieve_documents("What is inflation?")

    assert len(results) == 1
    assert results[0]["source"] == "chroma_error"
    assert "OPENAI_API_KEY" in results[0]["preview"]
    assert results[0]["score"] is None
    assert set(results[0].keys()) == RESULT_KEYS


def test_pinecone_backend_missing_key_returns_clear_error_in_same_shape(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    results = retrieve_documents("What is inflation?")

    assert len(results) == 1
    assert results[0]["source"] == "pinecone_error"
    assert "PINECONE_API_KEY" in results[0]["preview"]
    assert results[0]["score"] is None
    assert set(results[0].keys()) == RESULT_KEYS


def test_pinecone_backend_success_is_normalized_to_shared_shape(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")

    fake_result = {
        "matches": [
            {
                "id": "inflation.md::0",
                "text": "Inflation is the rate at which prices rise over time.",
                "metadata": {"source": "inflation.md", "chunk_id": 0, "title": "Inflation"},
                "score": 0.91,
            }
        ],
        "error": None,
    }

    with patch("src.rag.retrieval_router.query_pinecone", return_value=fake_result) as mock_query:
        results = retrieve_documents("What is inflation?", top_k=3)

    mock_query.assert_called_once_with("What is inflation?", top_k=3)
    assert results == [
        {
            "source": "inflation.md",
            "chunk": 0,
            "preview": "Inflation is the rate at which prices rise over time.",
            "score": 0.91,
        }
    ]


def test_pinecone_backend_passes_through_query_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")

    fake_result = {"matches": [], "error": "Network error while calling Pinecone."}

    with patch("src.rag.retrieval_router.query_pinecone", return_value=fake_result):
        results = retrieve_documents("What is inflation?")

    assert len(results) == 1
    assert results[0]["source"] == "pinecone_error"
    assert results[0]["preview"] == "Network error while calling Pinecone."


def test_all_backends_return_the_same_result_shape(monkeypatch):
    """The core contract of this router: whichever backend answers, the shape
    of what comes back never changes."""
    fake_vector_result = {
        "matches": [
            {"id": "a.md::0", "text": "some text", "metadata": {"source": "a.md", "chunk_id": 0}, "score": 0.5}
        ],
        "error": None,
    }

    monkeypatch.setenv("VECTOR_BACKEND", "keyword")
    keyword_results = retrieve_documents("What is inflation?")

    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    with patch("src.rag.retrieval_router.query_pinecone", return_value=fake_vector_result):
        pinecone_results = retrieve_documents("What is inflation?")

    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    with patch("src.rag.retrieval_router.query_chroma", return_value=fake_vector_result):
        chroma_results = retrieve_documents("What is inflation?")

    for results in (keyword_results, pinecone_results, chroma_results):
        assert results
        assert all(set(r.keys()) == RESULT_KEYS for r in results)
