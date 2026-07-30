from unittest.mock import MagicMock, patch

import pytest

from src.config import get_settings
from src.rag.pinecone_store import (
    PLACEHOLDER_PINECONE_API_KEY,
    PineconeRetriever,
    build_pinecone_index,
    create_pinecone_index_if_needed,
    query_pinecone,
)


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch):
    """get_settings() is @lru_cache'd — see tests/test_embeddings.py for why this
    needs clearing before and after every test in this file. Also pins
    EMBEDDING_PROVIDER to "openai" as this file's baseline, for the same
    reason documented there — these tests assume the OpenAI embedding path
    unless a test explicitly overrides it."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- Missing-key behavior: none of these need the `pinecone` package installed,
# since the key check happens before any lazy import. ---


def test_create_index_missing_pinecone_key_returns_clear_error(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    result = create_pinecone_index_if_needed()

    assert result is not None
    assert "PINECONE_API_KEY" in result["error"]


def test_create_index_placeholder_pinecone_key_returns_clear_error(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", PLACEHOLDER_PINECONE_API_KEY)

    result = create_pinecone_index_if_needed()

    assert result is not None
    assert "PINECONE_API_KEY" in result["error"]


def test_build_pinecone_index_missing_pinecone_key_returns_clear_error(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    result = build_pinecone_index()

    assert result["upserted"] == 0
    assert "PINECONE_API_KEY" in result["error"]


def test_query_pinecone_missing_pinecone_key_returns_clear_error(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    result = query_pinecone("What is inflation?")

    assert result["matches"] == []
    assert "PINECONE_API_KEY" in result["error"]


def test_pinecone_retriever_returns_error_document_when_key_missing(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    docs = PineconeRetriever().invoke("What is inflation?")

    assert len(docs) == 1
    assert "PINECONE_API_KEY" in docs[0].page_content
    assert docs[0].metadata["source"] == "pinecone_error"


# --- Success-path behavior: needs the `pinecone` package, mocked so no real
# network call happens. Skipped if `pinecone` isn't installed (it's optional). ---


def test_query_pinecone_missing_openai_key_with_real_pinecone_key_returns_clear_error(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with patch("pinecone.Pinecone"):
        result = query_pinecone("What is inflation?")

    assert result["matches"] == []
    assert "OPENAI_API_KEY" in result["error"]


def test_create_index_creates_when_missing(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "test-index")

    fake_client = MagicMock()
    fake_client.has_index.return_value = False

    with patch("pinecone.Pinecone", return_value=fake_client), patch("pinecone.ServerlessSpec") as fake_spec:
        result = create_pinecone_index_if_needed()

    assert result is None
    fake_client.has_index.assert_called_once_with("test-index")
    fake_client.create_index.assert_called_once()
    call_kwargs = fake_client.create_index.call_args.kwargs
    assert call_kwargs["name"] == "test-index"
    assert call_kwargs["dimension"] == 1536
    assert call_kwargs["metric"] == "cosine"
    fake_spec.assert_called_once_with(cloud="aws", region="us-east-1")


def test_create_index_skips_creation_when_index_already_exists(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")

    fake_client = MagicMock()
    fake_client.has_index.return_value = True

    with patch("pinecone.Pinecone", return_value=fake_client):
        result = create_pinecone_index_if_needed()

    assert result is None
    fake_client.create_index.assert_not_called()


def test_create_index_large_embedding_model_uses_3072_dimensions(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")

    fake_client = MagicMock()
    fake_client.has_index.return_value = False

    with patch("pinecone.Pinecone", return_value=fake_client), patch("pinecone.ServerlessSpec"):
        create_pinecone_index_if_needed()

    assert fake_client.create_index.call_args.kwargs["dimension"] == 3072


def test_create_index_local_embedding_provider_uses_384_dimensions(monkeypatch):
    """The critical correctness case: local (all-MiniLM-L6-v2) embeddings are 384-dim,
    not 1536 — sizing the index wrong here means every upsert fails with a dimension
    mismatch once real embeddings are involved."""
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    fake_client = MagicMock()
    fake_client.has_index.return_value = False

    with patch("pinecone.Pinecone", return_value=fake_client), patch("pinecone.ServerlessSpec"):
        create_pinecone_index_if_needed()

    assert fake_client.create_index.call_args.kwargs["dimension"] == 384


def test_build_pinecone_index_embeds_and_upserts_chunks(tmp_path, monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content about inflation.\n")

    fake_index = MagicMock()
    fake_client = MagicMock()
    fake_client.has_index.return_value = True
    fake_client.Index.return_value = fake_index

    with patch("pinecone.Pinecone", return_value=fake_client), patch(
        "src.rag.pinecone_store.embed_texts", return_value=[[0.1, 0.2, 0.3]]
    ):
        result = build_pinecone_index(docs_path=str(tmp_path))

    assert result == {"upserted": 1, "error": None}
    fake_index.upsert.assert_called_once()
    vectors = fake_index.upsert.call_args.kwargs["vectors"]
    assert len(vectors) == 1
    assert vectors[0]["id"] == "sample.md::0"
    assert vectors[0]["values"] == [0.1, 0.2, 0.3]
    assert vectors[0]["metadata"]["source"] == "sample.md"
    assert vectors[0]["metadata"]["text"] == "Some content about inflation."


def test_build_pinecone_index_no_documents_returns_clear_error(tmp_path, monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")

    fake_client = MagicMock()
    fake_client.has_index.return_value = True

    with patch("pinecone.Pinecone", return_value=fake_client):
        result = build_pinecone_index(docs_path=str(tmp_path))

    assert result["upserted"] == 0
    assert "No markdown documents found" in result["error"]


def test_query_pinecone_returns_matches_with_text_extracted_from_metadata(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    fake_match = MagicMock()
    fake_match.id = "inflation.md::0"
    fake_match.score = 0.87
    fake_match.metadata = {"source": "inflation.md", "chunk_id": 0, "title": "Inflation", "text": "Inflation is..."}

    fake_response = MagicMock()
    fake_response.matches = [fake_match]
    fake_index = MagicMock()
    fake_index.query.return_value = fake_response
    fake_client = MagicMock()
    fake_client.Index.return_value = fake_index

    with patch("pinecone.Pinecone", return_value=fake_client), patch(
        "src.rag.pinecone_store.get_embedding", return_value=[0.1, 0.2]
    ):
        result = query_pinecone("What is inflation?", top_k=3)

    assert result["error"] is None
    assert len(result["matches"]) == 1
    match = result["matches"][0]
    assert match["id"] == "inflation.md::0"
    assert match["text"] == "Inflation is..."
    assert match["score"] == 0.87
    assert "text" not in match["metadata"]  # extracted out, not duplicated
    assert match["metadata"]["title"] == "Inflation"
    fake_index.query.assert_called_once_with(vector=[0.1, 0.2], top_k=3, include_metadata=True)


def test_pinecone_retriever_returns_documents_on_success(monkeypatch):
    pytest.importorskip("pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk-real-key-123")

    fake_result = {
        "matches": [{"id": "a.md::0", "text": "Some text", "metadata": {"source": "a.md"}, "score": 0.9}],
        "error": None,
    }

    with patch("src.rag.pinecone_store.query_pinecone", return_value=fake_result):
        docs = PineconeRetriever(top_k=3).invoke("What is inflation?")

    assert len(docs) == 1
    assert docs[0].page_content == "Some text"
    assert docs[0].metadata == {"source": "a.md"}
