"""
Additional tests to boost coverage on session.py, validators.py, chat.py,
mcp_client.py, and caching/redis.py.
"""
import os
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"

from tests.conftest import FakeDB, FakeSessionService, FakeLLM, FakeMCPClient


# ════════════════════════════════════════
# session.py — more coverage
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_session_create_and_get():
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    retrieved = await session.get_session(sid)
    assert retrieved["user_id"] == "u1"


@pytest.mark.asyncio
async def test_session_get_sessions_by_user():
    session = FakeSessionService()
    await session.create_session("u1", "p1", "r1")
    await session.create_session("u1", "p1", "r2")
    await session.create_session("u2", "p1", "r1")
    sessions = await session.get_sessions_by_user("u1")
    assert len(sessions) == 2


@pytest.mark.asyncio
async def test_session_delete_chat_removes_from_memory():
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await session.add_turn(sid, "q", "a")
    db = FakeDB()
    await session.delete_chat(sid, user_id="u1", db=db)
    assert await session.get_session(sid) is None


@pytest.mark.asyncio
async def test_session_set_session_title():
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    db = FakeDB()
    db.save_session(sid, "u1", "p1")
    await session.set_session_title(sid, "My Session", db=db)
    assert session._sessions[sid]["title"] == "My Session"
    assert db._sessions[sid]["title"] == "My Session"


@pytest.mark.asyncio
async def test_session_get_history_empty_session_id():
    session = FakeSessionService()
    history = await session.get_history(None)
    assert history == []


@pytest.mark.asyncio
async def test_session_add_turn_no_session_id():
    """add_turn with None session_id should not raise."""
    session = FakeSessionService()
    await session.add_turn(None, "q", "a")  # Should be a no-op


@pytest.mark.asyncio
async def test_session_persist_session_already_in_db():
    """persist_session skips save_session if already in db."""
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    db = FakeDB()
    db.save_session(sid, "u1", "p1")  # Already there

    await session.persist_session(sid, db)
    # Should not error and still be in DB
    assert db.get_session(sid) is not None


# ════════════════════════════════════════
# validators.py — async full path
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_validate_chat_request_full_success(monkeypatch):
    """Full validate_chat_request passes when all checks pass."""
    from app.core.validators import validate_chat_request
    from app.models.request import ChatRequest

    db = FakeDB()
    db.seed_project("p1", "u1")
    db.seed_repo("r1", "p1")

    req = ChatRequest(query="hi", user_id="u1", project_id="p1", repo_id="r1", think=False)
    token_payload = {"sub": "u1"}

    result = await validate_chat_request(request=req, token_payload=token_payload, db=db)
    assert result["sub"] == "u1"


@pytest.mark.asyncio
async def test_validate_chat_request_repo_all_skips_repo_check(monkeypatch):
    """repo_id='all' skips the repo membership DB check."""
    from app.core.validators import validate_chat_request
    from app.models.request import ChatRequest

    db = FakeDB()
    db.seed_project("p1", "u1")
    # No repo seeded — but repo_id == 'all' so check is skipped

    req = ChatRequest(query="hi", user_id="u1", project_id="p1", repo_id="all", think=False)
    token_payload = {"sub": "u1"}

    result = await validate_chat_request(request=req, token_payload=token_payload, db=db)
    assert result["sub"] == "u1"


@pytest.mark.asyncio
async def test_validate_chat_request_missing_user_id():
    """Missing user_id raises ForbiddenException."""
    from app.core.validators import validate_chat_request
    from app.models.request import ChatRequest
    from app.core.exceptions import ForbiddenException

    db = FakeDB()
    req = ChatRequest(query="hi", user_id="", project_id="p1", think=False)
    token_payload = {"sub": "u1"}

    with pytest.raises(ForbiddenException):
        await validate_chat_request(request=req, token_payload=token_payload, db=db)


# ════════════════════════════════════════
# auth.py — get_token_from_request
# ════════════════════════════════════════

def test_get_token_from_request_no_header():
    from app.core.auth import get_token_from_request
    from app.core.exceptions import UnauthorizedException
    from fastapi import Request

    mock_req = MagicMock(spec=Request)
    mock_req.headers = {}
    with pytest.raises(UnauthorizedException):
        get_token_from_request(mock_req)


def test_get_token_from_request_bad_format():
    from app.core.auth import get_token_from_request
    from app.core.exceptions import UnauthorizedException
    from fastapi import Request

    mock_req = MagicMock(spec=Request)
    mock_req.headers = {"authorization": "Token abc"}
    with pytest.raises(UnauthorizedException):
        get_token_from_request(mock_req)


def test_get_token_from_request_valid_bearer():
    from app.core.auth import get_token_from_request
    from fastapi import Request
    from tests.conftest import make_jwt

    mock_req = MagicMock(spec=Request)
    token = make_jwt("user-1")
    mock_req.headers = {"authorization": f"Bearer {token}"}
    result = get_token_from_request(mock_req)
    assert result == token


# ════════════════════════════════════════
# mcp_client.py — additional paths
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_mcp_client_list_tools():
    """list_tools returns a list of dicts with name and description."""
    from app.services.mcp_client import MCPClient

    class _FakeTool:
        name = "format_kg_context"
        description = "Formats KG context"

    class _FakeListResult:
        tools = [_FakeTool()]

    fake_session = MagicMock()
    fake_session.list_tools = AsyncMock(return_value=_FakeListResult())

    client = MCPClient()
    client.session = fake_session

    tools = await client.list_tools()
    assert tools[0]["name"] == "format_kg_context"


@pytest.mark.asyncio
async def test_mcp_client_get_prompt():
    """get_prompt returns messages list."""
    from app.services.mcp_client import MCPClient

    class _FakeMsg:
        pass

    class _FakeResult:
        messages = [_FakeMsg()]

    fake_session = MagicMock()
    fake_session.get_prompt = AsyncMock(return_value=_FakeResult())

    client = MCPClient()
    client.session = fake_session

    result = await client.get_prompt("system_prompt", {"kg_context": "", "query": "hi"})
    assert len(result) == 1


# ════════════════════════════════════════
# chat.py — additional helpers
# ════════════════════════════════════════

def test_format_history_with_old_style_turns():
    """_format_history supports old-style {query, response} dict format."""
    from app.services.chat import ChatService

    turns = [
        {"query": "What is login?", "response": "It handles auth."},
    ]
    result = ChatService._format_history(turns)
    assert "What is login?" in result
    assert "It handles auth." in result


@pytest.mark.asyncio
async def test_chat_service_no_session_id_runs_without_history():
    """When session_id is None, history is empty and pipeline completes."""
    from app.services.chat import ChatService
    from app.models.request import ChatRequest
    from app.core.config import Settings

    settings = MagicMock(spec=Settings)
    settings.history_max_messages = 20
    settings.get_llm.return_value = FakeLLM()

    service = ChatService.__new__(ChatService)
    service.settings = settings
    service.llm_model = settings.get_llm()

    mcp = FakeMCPClient(
        tool_responses={
            "scope_check": {"decision": "ALLOWED", "reason": "ok"},
            "query_reformulator": {"rewritten_query": "What is login?"},
            "vector_search": {"status": "pass", "results": []},
            "format_kg_context": {"kg_context": ""},
            "get_cluster_summaries": {"status": "pass", "clusters": []},
        }
    )

    session = FakeSessionService()
    db = FakeDB()

    req = ChatRequest(
        query="What is login?",
        user_id="u1",
        project_id="p1",
        repo_id=None,
        session_id=None,  # No session
        think=False,
        return_context=False,
    )

    chunks = []
    async for chunk in service.chat(req, mcp, session, db):
        chunks.append(chunk)

    types = [c.type for c in chunks]
    assert "text" in types or "done" in types


# ════════════════════════════════════════
# RedisCaching — more method coverage
# ════════════════════════════════════════

def _make_isolated_cache():
    """Return a RedisCaching backed by an isolated fakeredis server."""
    try:
        import fakeredis
        import fakeredis.aioredis as fakeredis_async
        server = fakeredis.FakeServer()
        fake_redis = fakeredis_async.FakeRedis(server=server, decode_responses=True)
    except ImportError:
        pytest.skip("fakeredis not installed")

    from app.services.caching.redis import RedisCaching
    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300
    cache.history_max_messages = 20
    cache.history_max_turns = 50
    return cache


@pytest.mark.asyncio
async def test_redis_caching_add_turn_and_get_history():
    """add_turn + get_history via fakeredis."""
    cache = _make_isolated_cache()

    sid = "session:redis-turn-test"
    await cache.create_session(sid, {"session_id": sid, "user_id": "u1", "project_id": "p1"})
    await cache.add_turn(sid, "hello", "world")

    history = await cache.get_history(sid)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_redis_caching_set_and_get_session_title():
    """set_session_title updates the hash field."""
    cache = _make_isolated_cache()

    sid = "session:title-test"
    await cache.create_session(sid, {"session_id": sid, "user_id": "u1", "project_id": "p1"})
    await cache.set_session_title(sid, "New Title")

    data = await cache.get_session(sid)
    assert data["title"] == "New Title"


@pytest.mark.asyncio
async def test_redis_caching_delete_session():
    """delete_session removes session key and history key."""
    cache = _make_isolated_cache()

    sid = "session:delete-test"
    await cache.create_session(sid, {"session_id": sid, "user_id": "u1", "project_id": "p1"})
    await cache.add_turn(sid, "q", "a")

    await cache.delete_session(sid, user_id="u1")

    data = await cache.get_session(sid)
    assert data == {}


@pytest.mark.asyncio
async def test_redis_caching_list_sessions():
    """list_sessions returns all session keys (not history keys)."""
    cache = _make_isolated_cache()

    await cache.create_session("session:ls-1", {"session_id": "session:ls-1", "user_id": "u1", "project_id": "p1"})
    await cache.create_session("session:ls-2", {"session_id": "session:ls-2", "user_id": "u1", "project_id": "p1"})

    sessions = await cache.list_sessions()
    assert "session:ls-1" in sessions
    assert "session:ls-2" in sessions
    assert not any(s.endswith(":history") for s in sessions)


@pytest.mark.asyncio
async def test_redis_caching_rehydrate_history():
    """rehydrate_history populates Redis from DB-style messages."""
    cache = _make_isolated_cache()

    sid = "session:rehydrate-test"
    db_history = [
        {"role": "user", "content": "old q", "created_at": "2024-01-01", "metadata": {"id": "msg-1"}},
        {"role": "assistant", "content": "old a", "created_at": "2024-01-01", "metadata": {"id": "msg-2"}},
    ]

    await cache.rehydrate_history(sid, db_history)
    history = await cache.get_history(sid)
    assert len(history) == 2
    assert history[0]["content"] == "old q"
