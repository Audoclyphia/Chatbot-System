"""
Coverage boost for services/llm/openrouter.py
Covers: flush_stats, _append_jsonl, 402-fallback in call/call_json/stream,
        _count_tokens, _accumulate_stats, _reset_accumulated_stats.
"""
import os
import json
import pytest
import tempfile
from unittest.mock import MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


def _make_llm(tmp_log=None):
    from app.services.llm.openrouter import OpenRouter
    with patch("app.services.llm.openrouter.OpenAI"):
        llm = OpenRouter(model="test/model", api_key="fake-key",
                         token_log_path=tmp_log or "test_token_log.jsonl")
    return llm


# ── _count_tokens ─────────────────────────────────────────────────────────────
def test_count_tokens_basic():
    llm = _make_llm()
    count = llm._count_tokens("model", "hello world test")
    assert isinstance(count, int)
    assert count >= 0


# ── _reset_accumulated_stats ──────────────────────────────────────────────────
def test_reset_accumulated_stats_returns_fresh_dict():
    llm = _make_llm()
    stats = llm._reset_accumulated_stats()
    assert stats["call_count"] == 0
    assert stats["success_count"] == 0
    assert isinstance(stats["models_used"], set)
    assert stats["errors"] == []


# ── _accumulate_stats ─────────────────────────────────────────────────────────
def test_accumulate_stats_success():
    llm = _make_llm()
    llm._accumulate_stats("m1", 10, 5, 100, success=True)
    assert llm._accumulated_stats["success_count"] == 1
    assert llm._accumulated_stats["prompt_tokens"] == 10
    assert llm._accumulated_stats["total_tokens"] == 15


def test_accumulate_stats_failure_with_error():
    llm = _make_llm()
    llm._accumulate_stats("m1", None, None, 50, success=False, error="timeout")
    assert llm._accumulated_stats["failure_count"] == 1
    assert "timeout" in llm._accumulated_stats["errors"]


def test_accumulate_stats_no_tokens():
    llm = _make_llm()
    llm._accumulate_stats("m1", None, None, 100, success=True)
    assert llm._accumulated_stats["prompt_tokens"] == 0
    assert llm._accumulated_stats["total_tokens"] == 0


# ── flush_stats ───────────────────────────────────────────────────────────────
def test_flush_stats_no_calls_returns_empty():
    llm = _make_llm()
    result = llm.flush_stats(files=0, nodes=0, relations=0)
    assert result["call_count"] == 0


def test_flush_stats_with_calls_writes_jsonl():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        log_path = f.name

    llm = _make_llm(tmp_log=log_path)
    llm._accumulate_stats("m1", 10, 5, 100, success=True)
    result = llm.flush_stats(files=1, nodes=2, relations=3)

    assert result["call_count"] == 1
    assert result["success_count"] == 1

    with open(log_path) as f:
        line = f.readline()
    data = json.loads(line)
    assert data["files"] == 1
    assert data["nodes"] == 2

    # Stats reset after flush
    assert llm._accumulated_stats["call_count"] == 0

    import os as _os
    _os.unlink(log_path)


def test_flush_stats_with_errors_includes_them():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        log_path = f.name

    llm = _make_llm(tmp_log=log_path)
    llm._accumulate_stats("m1", None, None, 50, success=False, error="rate limit")
    llm.flush_stats(files=0, nodes=0, relations=0)

    with open(log_path) as f:
        line = f.readline()
    data = json.loads(line)
    assert "errors" in data
    assert "rate limit" in data["errors"]

    import os as _os
    _os.unlink(log_path)


# ── call — 402 fallback ───────────────────────────────────────────────────────
def test_call_falls_back_on_402():
    llm = _make_llm()
    llm.model_list = ["model-a", "model-b"]

    call_count = {"n": 0}

    def _side_effect(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("402 Payment Required")
        resp = MagicMock()
        resp.choices[0].message.content = "fallback response"
        resp.usage = None
        return resp

    llm._client.chat.completions.create.side_effect = _side_effect
    result = llm.call("test prompt")
    assert result == "fallback response"
    assert call_count["n"] == 2


def test_call_raises_non_402_error():
    llm = _make_llm()
    llm._client.chat.completions.create.side_effect = Exception("network error")

    with pytest.raises(Exception, match="network error"):
        llm.call("test prompt")


# ── call_json — error falls back to call ─────────────────────────────────────
def test_call_json_fallback_to_call_on_error():
    llm = _make_llm()

    calls = {"n": 0}

    def _side_effect(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1 and not kwargs.get("stream"):
            raise Exception("json format not supported")
        resp = MagicMock()
        resp.choices[0].message.content = '{"title": "fallback"}'
        resp.usage = None
        return resp

    llm._client.chat.completions.create.side_effect = _side_effect
    result = llm.call_json("give me json")
    # Should fall through to call()
    assert isinstance(result, str)


def test_call_json_402_fallback():
    llm = _make_llm()
    llm.model_list = ["model-a", "model-b"]
    call_count = {"n": 0}

    def _side_effect(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("402 Payment Required")
        resp = MagicMock()
        resp.choices[0].message.content = '{"key": "val"}'
        resp.usage = None
        return resp

    llm._client.chat.completions.create.side_effect = _side_effect
    result = llm.call_json("json prompt")
    assert isinstance(result, str)


# ── stream — 402 fallback ─────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_stream_falls_back_on_402():
    llm = _make_llm()
    llm.model_list = ["model-a", "model-b"]
    call_count = {"n": 0}

    class _FakeDelta:
        content = "chunk"

    class _FakeChoice:
        delta = _FakeDelta()

    class _FakeChunk:
        choices = [_FakeChoice()]
        usage = None

    def _side_effect(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("402 Payment Required")
        return iter([_FakeChunk()])

    llm._client.chat.completions.create.side_effect = _side_effect

    chunks = []
    async for chunk in llm.stream("test"):
        chunks.append(chunk)

    assert chunks == ["chunk"]
    assert call_count["n"] == 2


@pytest.mark.asyncio
async def test_stream_raises_non_402():
    llm = _make_llm()
    llm._client.chat.completions.create.side_effect = RuntimeError("server error")

    with pytest.raises(RuntimeError, match="server error"):
        async for _ in llm.stream("test"):
            pass


# ── repo_id property ─────────────────────────────────────────────────────────
def test_repo_id_property():
    llm = _make_llm()
    llm.model = "test/model"
    assert llm.repo_id == "test/model"


# ── missing api_key raises ValueError ────────────────────────────────────────
def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from app.services.llm.openrouter import OpenRouter
    with pytest.raises(ValueError, match="api_key"):
        with patch("app.services.llm.openrouter.OpenAI"):
            OpenRouter(model="test/model", api_key=None)


def test_missing_model_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    from app.services.llm.openrouter import OpenRouter
    with pytest.raises(ValueError, match="model"):
        with patch("app.services.llm.openrouter.OpenAI"):
            OpenRouter(model=None, api_key="key", model_list=None)
