"""
Tests 14-21: services/chat.py — highest priority.
All externals mocked via fakes from conftest.
"""
import json
import os
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

from tests.conftest import FakeLLM, FakeMCPClient, FakeSessionService, FakeDB
from app.models.request import ChatRequest
from app.models.response import ChunkStream
from app.core.exceptions import ForbiddenException
from app.services.chat import ChatService
from app.core.config import Settings


def _make_request(**kwargs):
    defaults = dict(
        query="What does login do?",
        user_id="user-1",
        project_id="proj-1",
        repo_id="repo-1",
        session_id="session:abc",
        think=False,
        return_context=False,
    )
    defaults.update(kwargs)
    return ChatRequest(**defaults)


def _make_service(llm=None):
    settings = MagicMock(spec=Settings)
    settings.history_max_messages = 20
    settings.get_llm.return_value = llm or FakeLLM()
    service = ChatService.__new__(ChatService)
    service.settings = settings
    service.llm_model = settings.get_llm()
    return service


def _allowed_guardrail():
    return {"decision": "ALLOWED", "reason": "ok"}


def _rejected_guardrail():
    return {"decision": "REJECTED", "reason": "Off topic."}


async def _collect(gen):
    chunks = []
    async for chunk in gen:
        chunks.append(chunk)
    return chunks


# ── Test 14 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_happy_path_guardrail_allowed_stream_done():
    """Happy path: guardrail ALLOWED → search → format → stream → 'done' chunk."""
    mcp = FakeMCPClient(
        tool_responses={
            "scope_check": _allowed_guardrail(),
            "query_reformulator": {"rewritten_query": "What does login do?"},
            "vector_search": {"status": "pass", "results": [
                {"uri": "u1", "name": "login", "kind": "FUNCTION", "file_path": "auth.py", "score": 0.9}
            ]},
            "format_kg_context": {"kg_context": "login does X"},
            "get_cluster_summaries": {"status": "pass", "clusters": []},
        }
    )
    session = FakeSessionService()
    await session.create_session("user-1", "proj-1", "repo-1")
    # Seed existing session
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request()

    chunks = await _collect(service.chat(req, mcp, session, db))
    types = [c.type for c in chunks]
    assert "text" in types
    assert "done" in types


# ── Test 15 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_guardrail_rejected_no_search_call():
    """Guardrail REJECTED → yields error/text chunk; vector_search never called."""
    called = {"search": False}

    async def _fake_call_tool(name, arguments=None):
        if name == "vector_search":
            called["search"] = True
        if name == "scope_check":
            return _rejected_guardrail()
        if name == "query_reformulator":
            return {"rewritten_query": "What does login do?"}
        if name == "get_cluster_summaries":
            return {"status": "pass", "clusters": []}
        return {"status": "pass", "results": []}

    mcp = MagicMock()
    mcp.call_tool = _fake_call_tool

    class _FakePromptMsg:
        class content:
            text = "sys"
    mcp.get_prompt = AsyncMock(return_value=[_FakePromptMsg()])

    session = FakeSessionService()
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request()

    chunks = await _collect(service.chat(req, mcp, session, db))
    assert not called["search"]
    # Should yield a text chunk with the rejection reason
    assert any(c.type in ("text", "error") for c in chunks)


# ── Test 16 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_think_true_calls_expand_and_rerank():
    """think=True → get_related_nodes and rerank_nodes are called."""
    called_tools = []

    async def _fake_call_tool(name, arguments=None):
        called_tools.append(name)
        if name == "scope_check":
            return _allowed_guardrail()
        if name == "query_reformulator":
            return {"rewritten_query": "login"}
        if name == "vector_search":
            return {"status": "pass", "results": [{"uri": "u1", "name": "n", "kind": "FUNCTION", "file_path": "f.py", "score": 0.9}]}
        if name == "get_related_nodes":
            return {"status": "pass", "related_nodes": []}
        if name == "rerank_nodes":
            return {"status": "pass", "results": [{"uri": "u1", "name": "n", "kind": "FUNCTION", "file_path": "f.py", "score": 0.9}]}
        if name == "format_kg_context":
            return {"kg_context": "context"}
        if name == "get_cluster_summaries":
            return {"status": "pass", "clusters": []}
        return {"status": "pass", "results": []}

    class _FakePromptMsg:
        class content:
            text = "sys"

    mcp = MagicMock()
    mcp.call_tool = _fake_call_tool
    mcp.get_prompt = AsyncMock(return_value=[_FakePromptMsg()])

    session = FakeSessionService()
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request(think=True)

    await _collect(service.chat(req, mcp, session, db))
    assert "get_related_nodes" in called_tools
    assert "rerank_nodes" in called_tools


# ── Test 17 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_think_false_skips_rerank():
    """think=False → rerank_nodes is NOT called."""
    called_tools = []

    async def _fake_call_tool(name, arguments=None):
        called_tools.append(name)
        if name == "scope_check":
            return _allowed_guardrail()
        if name == "query_reformulator":
            return {"rewritten_query": "login"}
        if name == "vector_search":
            return {"status": "pass", "results": []}
        if name == "format_kg_context":
            return {"kg_context": ""}
        if name == "get_cluster_summaries":
            return {"status": "pass", "clusters": []}
        return {"status": "pass", "results": []}

    class _FakePromptMsg:
        class content:
            text = "sys"

    mcp = MagicMock()
    mcp.call_tool = _fake_call_tool
    mcp.get_prompt = AsyncMock(return_value=[_FakePromptMsg()])

    session = FakeSessionService()
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request(think=False)

    await _collect(service.chat(req, mcp, session, db))
    assert "rerank_nodes" not in called_tools


# ── Test 18 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_return_context_true_yields_context_chunk():
    """return_context=True → a chunk with type='context' is yielded."""
    mcp = FakeMCPClient(
        tool_responses={
            "scope_check": _allowed_guardrail(),
            "query_reformulator": {"rewritten_query": "login"},
            "vector_search": {"status": "pass", "results": []},
            "format_kg_context": {"kg_context": ""},
            "get_cluster_summaries": {"status": "pass", "clusters": []},
        }
    )
    session = FakeSessionService()
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request(return_context=True)

    chunks = await _collect(service.chat(req, mcp, session, db))
    assert any(c.type == "context" for c in chunks)


# ── Test 19 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_session_user_mismatch_raises_forbidden():
    """Session owned by a different user → ForbiddenException bubbles as error chunk."""
    mcp = FakeMCPClient()
    session = FakeSessionService()
    # Session belongs to 'other-user', not 'user-1'
    session._sessions["session:abc"] = {
        "session_id": "session:abc",
        "user_id": "other-user",
        "project_id": "proj-1",
    }
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request()

    chunks = await _collect(service.chat(req, mcp, session, db))
    # The pipeline catches the exception and yields an error chunk
    assert any(c.type == "error" for c in chunks)


# ── Test 20 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_empty_search_results_uses_fallback_context():
    """
    TC-CB-03-03 | Unit | ChatService.chat → fallback kg_context string

    When vector search returns no results, the pipeline substitutes a fallback
    context string and the LLM still produces a response; the stream terminates
    normally with type='done'.
    """
    format_called_with = {}

    async def _fake_call_tool(name, arguments=None):
        if name == "scope_check":
            return _allowed_guardrail()
        if name == "query_reformulator":
            return {"rewritten_query": "login"}
        if name == "vector_search":
            # Empty results — triggers fallback path
            return {"status": "pass", "results": []}
        if name == "format_kg_context":
            format_called_with["nodes"] = arguments.get("nodes") if arguments else None
            return {"kg_context": "No relevant nodes were retrieved from the Knowledge Graph."}
        if name == "get_cluster_summaries":
            return {"status": "pass", "clusters": []}
        return {"status": "pass"}

    class _FakePromptMsg:
        class content:
            text = "sys"

    mcp = MagicMock()
    mcp.call_tool = _fake_call_tool
    mcp.get_prompt = AsyncMock(return_value=[_FakePromptMsg()])

    session = FakeSessionService()
    session._sessions["session:abc"] = {"session_id": "session:abc", "user_id": "user-1", "project_id": "proj-1"}
    session._history["session:abc"] = []

    db = FakeDB()
    service = _make_service()
    req = _make_request()

    chunks = await _collect(service.chat(req, mcp, session, db))
    types = [c.type for c in chunks]

    # The stream must terminate normally with a 'done' sentinel — never hang or
    # raise an exception — even when the KG returned no matches.
    assert "done" in types, \
        f"Stream must terminate with type='done' even on empty KG results. Got: {types}"

    # The LLM must still produce at least one text chunk (fallback context used)
    assert "text" in types, \
        f"LLM must still respond using the fallback context. Got: {types}"

    # No hard error chunk should be emitted for an empty-results scenario
    assert "error" not in types, \
        f"An empty KG result must not produce an error chunk. Got: {types}"


# ── Test 21 ─────────────────────────────────────────────────────────────────
def test_format_history_empty():
    """_format_history([]) returns empty string."""
    assert ChatService._format_history([]) == ""


def test_format_history_with_turns():
    """_format_history with turns produces a block containing user/assistant labels."""
    turns = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    result = ChatService._format_history(turns)
    assert "User" in result
    assert "Assistant" in result
    assert "Hello" in result


def test_extract_uris():
    """_extract_uris pulls out the 'uri' field from each result."""
    search_result = {
        "results": [
            {"uri": "u1", "name": "foo"},
            {"uri": "u2", "name": "bar"},
            {"name": "no-uri"},
        ]
    }
    uris = ChatService._extract_uris(search_result)
    assert uris == ["u1", "u2"]


@pytest.mark.asyncio
async def test_generate_title_returns_string():
    """_generate_title returns a non-empty string."""
    with patch("app.services.chat.get_settings") as mock_settings:
        mock_llm = FakeLLM(json_response='{"title": "Login Function"}')
        mock_settings.return_value.get_llm.return_value = mock_llm
        title = await ChatService._generate_title("What does login do?", "It handles auth.")
    assert isinstance(title, str)
    assert len(title) > 0
