from unittest.mock import MagicMock, patch

import pytest

from src.config import get_settings
from src.rag.chroma_store import build_chroma_index, query_chroma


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


# --- Missing-key behavior: none of these need the `chromadb` package installed,
# since get_openai_embedding()/embed_texts() raise before any chromadb access. ---


def test_build_chroma_index_missing_openai_key_returns_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content about inflation.\n")

    result = build_chroma_index(docs_path=str(tmp_path))

    assert result["upserted"] == 0
    assert "OPENAI_API_KEY" in result["error"]


def test_build_chroma_index_no_documents_returns_clear_error(tmp_path):
    result = build_chroma_index(docs_path=str(tmp_path))

    assert result["upserted"] == 0
    assert "No markdown documents found" in result["error"]


def test_query_chroma_missing_openai_key_returns_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = query_chroma("What is inflation?")

    assert result["matches"] == []
    assert "OPENAI_API_KEY" in result["error"]


def test_build_chroma_index_reports_progress_without_needing_chromadb(tmp_path, monkeypatch):
    """Progress messages up through embedding should fire even if OPENAI_API_KEY
    is missing and chromadb is never actually reached."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content.\n")

    messages = []
    build_chroma_index(docs_path=str(tmp_path), on_progress=messages.append)

    assert any("loading" in m.lower() for m in messages)
    assert any("chunk" in m.lower() for m in messages)
    assert any("embedding" in m.lower() for m in messages)


# --- Success-path behavior: needs the `chromadb` package, mocked so no real
# on-disk index or network call happens. Skipped if `chromadb` isn't installed
# (it's optional). ---


def test_build_chroma_index_creates_collection_and_upserts_chunks(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")
    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content about inflation.\n")

    fake_collection = MagicMock()
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.embed_texts", return_value=[[0.1, 0.2, 0.3]]
    ):
        result = build_chroma_index(docs_path=str(tmp_path))

    assert result == {"upserted": 1, "error": None}
    fake_collection.upsert.assert_called_once()
    call_kwargs = fake_collection.upsert.call_args.kwargs
    assert call_kwargs["ids"] == ["sample.md::0"]
    assert call_kwargs["embeddings"] == [[0.1, 0.2, 0.3]]
    assert call_kwargs["documents"] == ["Some content about inflation."]
    assert call_kwargs["metadatas"][0]["source"] == "sample.md"


def test_build_chroma_index_reports_all_progress_stages(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")
    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content.\n")

    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = MagicMock()

    messages = []
    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.embed_texts", return_value=[[0.1, 0.2]]
    ):
        build_chroma_index(docs_path=str(tmp_path), on_progress=messages.append)

    joined = " | ".join(messages).lower()
    assert "loading" in joined
    assert "chunk" in joined
    assert "embedding" in joined
    assert "chroma" in joined


def test_build_chroma_index_progress_names_the_configured_provider(tmp_path, monkeypatch):
    """Progress output should say which provider is in use — helpful when
    switching between "openai" (costs credits) and "local" (free)."""
    pytest.importorskip("chromadb")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    (tmp_path / "sample.md").write_text("# Doc\n\n## Section\n\nSome content.\n")

    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = MagicMock()

    messages = []
    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.embed_texts", return_value=[[0.1, 0.2]]
    ):
        build_chroma_index(docs_path=str(tmp_path), on_progress=messages.append)

    assert any("local" in m.lower() for m in messages)


def test_query_chroma_uses_provider_agnostic_get_embedding(monkeypatch):
    """query_chroma() must call get_embedding() (provider-aware), not
    get_openai_embedding() directly — otherwise EMBEDDING_PROVIDER=local
    queries would still try to call OpenAI, breaking local-only usage."""
    pytest.importorskip("chromadb")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    fake_collection = MagicMock()
    fake_collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.get_embedding", return_value=[0.1, 0.2]
    ) as mock_get_embedding:
        query_chroma("What is inflation?")

    mock_get_embedding.assert_called_once_with("What is inflation?")


def test_create_collection_uses_configured_name_and_cosine_metric(monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "test-collection")

    fake_collection = MagicMock()
    fake_collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.get_embedding", return_value=[0.1, 0.2]
    ):
        query_chroma("anything")  # triggers _get_chroma_collection() internally

    fake_client.get_or_create_collection.assert_called_once_with(
        name="test-collection", metadata={"hnsw:space": "cosine"}
    )


def test_query_chroma_returns_matches_with_correct_shape(monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    fake_collection = MagicMock()
    fake_collection.query.return_value = {
        "ids": [["inflation.md::0"]],
        "documents": [["Inflation is the rate at which prices rise."]],
        "metadatas": [[{"source": "inflation.md", "chunk_id": 0, "title": "Inflation"}]],
        "distances": [[0.08]],
    }
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.get_embedding", return_value=[0.1, 0.2]
    ):
        result = query_chroma("What is inflation?", top_k=3)

    assert result["error"] is None
    assert len(result["matches"]) == 1
    match = result["matches"][0]
    assert match["id"] == "inflation.md::0"
    assert match["text"] == "Inflation is the rate at which prices rise."
    assert match["score"] == 0.08
    assert match["metadata"]["title"] == "Inflation"
    fake_collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2]], n_results=3, include=["documents", "metadatas", "distances"]
    )


def test_query_chroma_empty_collection_returns_clear_error(monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    fake_collection = MagicMock()
    fake_collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    fake_client = MagicMock()
    fake_client.get_or_create_collection.return_value = fake_collection

    with patch("chromadb.PersistentClient", return_value=fake_client), patch(
        "src.rag.chroma_store.get_embedding", return_value=[0.1, 0.2]
    ):
        result = query_chroma("What is inflation?")

    assert result["matches"] == []
    assert result["error"] is not None
