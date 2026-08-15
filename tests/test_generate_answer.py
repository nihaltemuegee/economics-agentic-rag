from unittest.mock import Mock, patch

import pytest

from src.config import get_settings
from src.graph.nodes import generate_answer


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """get_settings() is @lru_cache'd — see tests/test_retriever.py for why this
    needs clearing before and after every test that touches env-driven settings."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _mock_response(payload, status_ok=True):
    mock = Mock()
    mock.json.return_value = payload
    if status_ok:
        mock.raise_for_status.return_value = None
    else:
        mock.raise_for_status.side_effect = Exception("HTTP error")
    return mock


def test_local_provider_calls_ollama_and_returns_its_response(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    state = {"question": "What is inflation?", "documents": []}
    with patch(
        "src.graph.nodes.requests.post",
        return_value=_mock_response({"response": "Inflation is a general rise in prices."}),
    ) as mock_post:
        result = generate_answer(state)

    assert result["answer"] == "Inflation is a general rise in prices."
    mock_post.assert_called_once()
    assert mock_post.call_args.args[0] == "http://localhost:11434/api/generate"
    assert mock_post.call_args.kwargs["json"]["model"] == "llama3.2"
    assert mock_post.call_args.kwargs["json"]["stream"] is False


def test_local_provider_falls_back_to_template_when_ollama_is_unreachable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post", side_effect=ConnectionError("Connection refused")):
        result = generate_answer(state)

    assert "20.00%" in result["answer"]
    assert "Ollama" in result["answer"]
    assert "Connection refused" in result["answer"]


def test_local_provider_falls_back_when_ollama_response_has_no_response_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post", return_value=_mock_response({"unexpected": "shape"})):
        result = generate_answer(state)

    assert "20.00%" in result["answer"]
    assert "Ollama" in result["answer"]


def test_default_provider_is_openai_and_unaffected_by_local_support(monkeypatch):
    """Regression test: adding LLM_PROVIDER=local must not change default behavior."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post") as mock_post:
        result = generate_answer(state)

    mock_post.assert_not_called()
    assert "OPENAI_API_KEY not set" in result["answer"]


def test_groq_provider_calls_groq_and_returns_its_response(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")

    state = {"question": "What is inflation?", "documents": []}
    groq_payload = {"choices": [{"message": {"content": "Inflation is a general rise in prices."}}]}
    with patch(
        "src.graph.nodes.requests.post", return_value=_mock_response(groq_payload)
    ) as mock_post:
        result = generate_answer(state)

    assert result["answer"] == "Inflation is a general rise in prices."
    mock_post.assert_called_once()
    assert mock_post.call_args.args[0] == "https://api.groq.com/openai/v1/chat/completions"
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer gsk_test_key"
    assert mock_post.call_args.kwargs["json"]["model"] == "openai/gpt-oss-20b"
    messages = mock_post.call_args.kwargs["json"]["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert "What is inflation?" in messages[0]["content"]


def test_groq_provider_falls_back_when_api_key_missing(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post") as mock_post:
        result = generate_answer(state)

    mock_post.assert_not_called()
    assert "20.00%" in result["answer"]
    assert "GROQ_API_KEY" in result["answer"]


def test_groq_provider_falls_back_on_placeholder_api_key(monkeypatch):
    """Regression test: the .env.example placeholder must not reach the live API."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post") as mock_post:
        result = generate_answer(state)

    mock_post.assert_not_called()
    assert "GROQ_API_KEY" in result["answer"]


def test_groq_provider_falls_back_to_template_when_unreachable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    state = {"question": "What is inflation?", "documents": [], "calculation_result": "20.00%"}
    with patch("src.graph.nodes.requests.post", side_effect=ConnectionError("Connection refused")):
        result = generate_answer(state)

    assert "20.00%" in result["answer"]
    assert "Groq" in result["answer"]
    assert "Connection refused" in result["answer"]
