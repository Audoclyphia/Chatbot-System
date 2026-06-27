"""
Tests 41-43: services/llm/mock.py + services/llm/openrouter.py
"""
import os
import json
import pytest
from unittest.mock import MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


# ── Test 41 ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_mock_llm_stream_yields_chunks():
    """MockLLM.stream yields non-empty string chunks."""
    from app.services.llm.mock import MockLLM

    llm = MockLLM()
    chunks = []
    async for chunk in llm.stream("test prompt"):
        chunks.append(chunk)

    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)
    full = "".join(chunks)
    assert len(full) > 0


def test_mock_llm_call_returns_string():
    """MockLLM.call returns a non-empty string."""
    from app.services.llm.mock import MockLLM

    llm = MockLLM()
    result = llm.call("some prompt")
    assert isinstance(result, str)
    assert len(result) > 0


def test_mock_llm_call_json_returns_valid_json():
    """MockLLM.call_json returns a JSON-parseable string."""
    from app.services.llm.mock import MockLLM

    llm = MockLLM()
    raw = llm.call_json("title prompt")
    data = json.loads(raw)
    assert "title" in data


# ── Test 42 ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_openrouter_stream_parses_sse_chunks():
    """OpenRouterLLM.stream parses SSE chunks (mock HTTP)."""

    # Build a fake streaming response that yields delta content
    class _FakeDelta:
        content = "hello"

    class _FakeChoice:
        delta = _FakeDelta()

    class _FakeChunk:
        choices = [_FakeChoice()]
        usage = None

    class _FakeFinalChunk:
        choices = []

        class _FakeUsage:
            prompt_tokens = 10
            completion_tokens = 5

        usage = _FakeUsage()

    fake_stream = iter([_FakeChunk(), _FakeChunk(), _FakeFinalChunk()])

    fake_response_obj = MagicMock()
    fake_response_obj.__iter__ = MagicMock(return_value=fake_stream)

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = fake_response_obj

    with patch("app.services.llm.openrouter.OpenAI", return_value=mock_client):
        from app.services.llm.openrouter import OpenRouter

        llm = OpenRouter(model="test/model", api_key="fake-key")
        llm._client = mock_client

        chunks = []
        async for chunk in llm.stream("test prompt"):
            chunks.append(chunk)

        assert len(chunks) == 2  # Two "hello" chunks from the two fake chunks
        assert all(c == "hello" for c in chunks)


# ── Test 43 ──────────────────────────────────────────────────────────────────
def test_openrouter_call_json_extracts_json_object():
    """OpenRouterLLM.call_json returns a JSON string that parses correctly."""

    class _FakeUsage:
        prompt_tokens = 10
        completion_tokens = 5

    class _FakeMessage:
        content = '{"decision": "ALLOWED", "reason": "repo scoped"}'

    class _FakeChoice:
        message = _FakeMessage()

    class _FakeResponse:
        choices = [_FakeChoice()]
        usage = _FakeUsage()

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _FakeResponse()

    with patch("app.services.llm.openrouter.OpenAI", return_value=mock_client):
        from app.services.llm.openrouter import OpenRouter

        llm = OpenRouter(model="test/model", api_key="fake-key")
        llm._client = mock_client

        raw = llm.call_json("classify this query")
        data = json.loads(raw)
        assert data["decision"] == "ALLOWED"
