from unittest.mock import MagicMock, patch

import pytest

from src.config import get_settings
from src.rag.embeddings import (
    LOCAL_EMBEDDING_MODEL,
    PLACEHOLDER_OPENAI_API_KEY,
    _local_model_cache,
    embed_texts,
    get_embedding,
    get_local_embedding,
    get_openai_embedding,
    validate_vector_backend_config,
)


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch):
    """get_settings() is @lru_cache'd, so clear it before and after every test here —
    otherwise a value set via monkeypatch in one test can leak into later tests
    (in this file or others) once monkeypatch reverts the env but the cache doesn't
    know to re-read it.

    Also pins EMBEDDING_PROVIDER to "openai" as this file's baseline — these
    tests are about the OpenAI-specific functions unless a test explicitly
    opts into "local". Without this, a developer's real .env (e.g. with
    EMBEDDING_PROVIDER=local set to work around insufficient OpenAI quota)
    leaks into the test process via fred.py's module-level load_dotenv(),
    silently breaking every OpenAI-path assertion here.

    Also clears _local_model_cache (embeddings.py's module-level cache of the
    loaded sentence-transformers model) — otherwise a mocked model object
    cached by one test would leak into later tests that expect a fresh
    (also mocked, but differently configured) one."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    get_settings.cache_clear()
    _local_model_cache.clear()
    yield
    get_settings.cache_clear()
    _local_model_cache.clear()


def test_default_keyword_backend_needs_no_api_key(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "keyword")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert validate_vector_backend_config() is None


def test_chroma_backend_missing_api_key_returns_clear_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = validate_vector_backend_config()

    assert result is not None
    assert "OPENAI_API_KEY" in result["error"]


def test_pinecone_backend_missing_api_key_returns_clear_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = validate_vector_backend_config()

    assert result is not None
    assert "OPENAI_API_KEY" in result["error"]


def test_chroma_backend_placeholder_api_key_returns_clear_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("OPENAI_API_KEY", PLACEHOLDER_OPENAI_API_KEY)

    result = validate_vector_backend_config()

    assert result is not None
    assert "OPENAI_API_KEY" in result["error"]


def test_chroma_backend_with_real_api_key_is_valid(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    assert validate_vector_backend_config() is None


def test_pinecone_backend_with_real_api_key_is_valid(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    assert validate_vector_backend_config() is None


def test_invalid_vector_backend_returns_clear_error(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "faiss")

    result = validate_vector_backend_config()

    assert result is not None
    assert "faiss" in result["error"]
    assert "keyword" in result["error"] and "chroma" in result["error"] and "pinecone" in result["error"]


def test_settings_expose_new_vector_config_fields(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")

    settings = get_settings()

    assert settings.vector_backend == "chroma"
    assert settings.embedding_provider == "openai"
    assert settings.openai_embedding_model == "text-embedding-3-large"


def test_get_openai_embedding_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_openai_embedding("inflation")


def test_get_openai_embedding_placeholder_api_key_raises_clear_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", PLACEHOLDER_OPENAI_API_KEY)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_openai_embedding("inflation")


def test_embed_texts_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        embed_texts(["inflation", "gdp"])


def test_embed_texts_empty_list_short_circuits_without_needing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert embed_texts([]) == []


def test_get_openai_embedding_calls_api_and_returns_vector(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    fake_response = MagicMock()
    fake_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    fake_client = MagicMock()
    fake_client.embeddings.create.return_value = fake_response

    with patch("openai.OpenAI", return_value=fake_client) as mock_openai_cls:
        result = get_openai_embedding("What is inflation?")

    assert result == [0.1, 0.2, 0.3]
    mock_openai_cls.assert_called_once_with(api_key="sk-real-key-123")
    fake_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small", input="What is inflation?"
    )


def test_get_openai_embedding_uses_configured_model(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")

    fake_response = MagicMock()
    fake_response.data = [MagicMock(embedding=[0.5])]
    fake_client = MagicMock()
    fake_client.embeddings.create.return_value = fake_response

    with patch("openai.OpenAI", return_value=fake_client):
        get_openai_embedding("gdp")

    fake_client.embeddings.create.assert_called_once_with(model="text-embedding-3-large", input="gdp")


def test_embed_texts_batches_all_texts_in_a_single_api_call(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key-123")

    fake_response = MagicMock()
    fake_response.data = [MagicMock(embedding=[0.1, 0.2]), MagicMock(embedding=[0.3, 0.4])]
    fake_client = MagicMock()
    fake_client.embeddings.create.return_value = fake_response

    with patch("openai.OpenAI", return_value=fake_client):
        result = embed_texts(["inflation", "gdp"])

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    # One call for both texts — real batching, not a loop of single calls.
    fake_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small", input=["inflation", "gdp"]
    )


# --- Provider dispatch: get_embedding()/embed_texts() must call the right
# provider-specific function based on EMBEDDING_PROVIDER. ---


def test_get_embedding_dispatches_to_openai_by_default(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")

    with patch("src.rag.embeddings.get_openai_embedding", return_value=[0.1]) as mock_openai, patch(
        "src.rag.embeddings.get_local_embedding"
    ) as mock_local:
        result = get_embedding("inflation")

    assert result == [0.1]
    mock_openai.assert_called_once_with("inflation")
    mock_local.assert_not_called()


def test_get_embedding_dispatches_to_local_when_configured(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    with patch("src.rag.embeddings.get_local_embedding", return_value=[0.2]) as mock_local, patch(
        "src.rag.embeddings.get_openai_embedding"
    ) as mock_openai:
        result = get_embedding("inflation")

    assert result == [0.2]
    mock_local.assert_called_once_with("inflation")
    mock_openai.assert_not_called()


def test_embed_texts_dispatches_to_local_when_configured(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    with patch("src.rag.embeddings._embed_texts_local", return_value=[[0.1], [0.2]]) as mock_local:
        result = embed_texts(["inflation", "gdp"])

    assert result == [[0.1], [0.2]]
    mock_local.assert_called_once_with(["inflation", "gdp"])


def test_embed_texts_empty_list_short_circuits_before_checking_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    with patch("src.rag.embeddings._embed_texts_local") as mock_local:
        assert embed_texts([]) == []

    mock_local.assert_not_called()


# --- Local embedding behavior: needs the `sentence-transformers` package,
# mocked so no real model download/inference happens. Skipped if the package
# isn't installed (it's optional). ---


def test_get_local_embedding_returns_a_list_of_floats(monkeypatch):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    fake_vector = MagicMock()
    fake_vector.tolist.return_value = [0.1, 0.2, 0.3]
    fake_model = MagicMock()
    fake_model.encode.return_value = fake_vector

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model) as mock_cls:
        result = get_local_embedding("What is inflation?")

    assert result == [0.1, 0.2, 0.3]
    mock_cls.assert_called_once_with(LOCAL_EMBEDDING_MODEL)
    fake_model.encode.assert_called_once_with("What is inflation?")


def test_embed_texts_local_batches_all_texts_in_one_encode_call(monkeypatch):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    fake_vectors = [MagicMock(), MagicMock()]
    fake_vectors[0].tolist.return_value = [0.1, 0.2]
    fake_vectors[1].tolist.return_value = [0.3, 0.4]
    fake_model = MagicMock()
    fake_model.encode.return_value = fake_vectors

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model):
        result = embed_texts(["inflation", "gdp"])

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    # One encode() call for both texts, not a loop of single calls.
    fake_model.encode.assert_called_once_with(["inflation", "gdp"])


def test_local_model_is_loaded_once_and_cached_across_calls(monkeypatch):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")

    fake_vector = MagicMock()
    fake_vector.tolist.return_value = [0.1]
    fake_model = MagicMock()
    fake_model.encode.return_value = fake_vector

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model) as mock_cls:
        get_local_embedding("inflation")
        get_local_embedding("gdp")

    # Two embed calls, but the model itself is only constructed once.
    mock_cls.assert_called_once_with(LOCAL_EMBEDDING_MODEL)
    assert fake_model.encode.call_count == 2


def test_local_embedding_missing_package_raises_clear_error():
    """Only meaningful if sentence-transformers genuinely isn't installed here —
    skip rather than give a false pass/fail if a future environment has it."""
    try:
        import sentence_transformers  # noqa: F401

        pytest.skip("sentence-transformers is installed in this environment.")
    except ImportError:
        pass

    with pytest.raises(ValueError, match="sentence-transformers"):
        get_local_embedding("inflation")
