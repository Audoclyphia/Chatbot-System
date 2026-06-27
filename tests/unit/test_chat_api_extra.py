"""
Coverage boost for api/routes/chat.py — history fallback from DB,
delete fallback from DB, repo_id != None branch, and reranker/embedding
extra paths.
"""
import os
import json
import pytest
from unittest.mock import MagicMock, AsyncMock
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"

from tests.conftest import make_jwt, FakeSessionService, FakeDB, FakeMCPClient, FakeLLM
from app.models.response import ChunkStream
from app.core.exceptions import ChatbotException, chatbot_exception_handler, SessionNotFound


def _build_chat_app(fake_session, fake_db, fake_mcp=None, chat_svc=None):
    from app.api.routes.chat import router
    from app.api import dependencies
    from app.core.validators import validate_chat_request
    from app.core.auth import get_current_user
    from app.models.request import ChatRequest
    from fastapi import Request as FR
    from fastapi.exceptions import RequestValidationError
    from app.core.exceptions import validation_exception_handler

    if fake_mcp is None:
        fake_mcp = FakeMCPClient()

    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ChatbotException, chatbot_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)

    app.dependency_overrides[dependencies.get_session_service]  = lambda: fake_session
    app.dependency_overrides[dependencies.get_postgresql_db]    = lambda: fake_db
    app.dependency_overrides[dependencies.get_mcp_client]       = lambda: fake_mcp

    if chat_svc:
        app.dependency_overrides[dependencies.get_chat_service] = lambda: chat_svc

    async def _bypass_validate(request: ChatRequest):
        return {"sub": request.user_id}

    async def _fake_current_user(request: FR):
        from app.core.auth import get_token_from_request, verify_token
        token = get_token_from_request(request)
        return verify_token(token)

    app.dependency_overrides[validate_chat_request] = _bypass_validate
    app.dependency_overrides[get_current_user]      = _fake_current_user

    kg_mock = MagicMock()
    kg_mock.set_repo_id    = MagicMock()
    kg_mock.set_project_id = MagicMock()
    app.dependency_overrides[dependencies.get_knowledge_graph] = lambda: kg_mock

    return app


def _stream_svc():
    async def _fake_chat(request, mcp, session, db):
        yield ChunkStream(content="Hello", type="text",
                          session_id=request.session_id)
        yield ChunkStream(content="", type="done",
                          session_id=request.session_id)
    svc = MagicMock()
    svc.chat = _fake_chat
    return svc


TOKEN = make_jwt("user-1")
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


# ── GET /chat/session/{id}/history — session NOT in Redis → fallback to DB ───
def test_get_history_fallback_from_db():
    fake_session = FakeSessionService()
    # Session NOT in Redis (empty), but IS in DB
    fake_db = FakeDB()
    fake_db.save_session("session:hist-db", "user-1", "proj-1")
    fake_db.save_message("session:hist-db", "user", "DB question")
    fake_db.save_message("session:hist-db", "assistant", "DB answer")

    app = _build_chat_app(fake_session, fake_db, chat_svc=_stream_svc())
    client = TestClient(app)

    resp = client.get("/chat/session/hist-db/history", headers=HEADERS)
    assert resp.status_code == 200
    history = resp.json()["history"]
    assert len(history) == 2


def test_get_history_session_not_in_redis_and_not_in_db_returns_404():
    fake_session = FakeSessionService()
    fake_db = FakeDB()

    app = _build_chat_app(fake_session, fake_db, chat_svc=_stream_svc())
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get("/chat/session/ghost-session/history", headers=HEADERS)
    assert resp.status_code == 404


# ── DELETE /chat/history/{id} — session not in Redis → fallback to DB ────────
def test_delete_history_fallback_from_db():
    fake_session = FakeSessionService()
    fake_db = FakeDB()
    fake_db.save_session("session:del-db", "user-1", "proj-1")
    fake_db.save_message("session:del-db", "user", "msg")

    app = _build_chat_app(fake_session, fake_db, chat_svc=_stream_svc())
    client = TestClient(app)

    resp = client.delete("/chat/history/del-db", headers=HEADERS)
    assert resp.status_code == 200


def test_delete_history_not_found_returns_404():
    fake_session = FakeSessionService()
    fake_db = FakeDB()

    app = _build_chat_app(fake_session, fake_db, chat_svc=_stream_svc())
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.delete("/chat/history/no-such-session", headers=HEADERS)
    assert resp.status_code == 404


# ── DELETE /chat/history — session in Redis but no history → fallback to DB ──
def test_delete_history_redis_has_session_no_history_fallback_db():
    fake_session = FakeSessionService()
    fake_session._sessions["session:empty-hist"] = {
        "session_id": "session:empty-hist",
        "user_id": "user-1",
        "project_id": "proj-1",
    }
    # Empty history in Redis
    fake_session._history["session:empty-hist"] = []

    fake_db = FakeDB()
    fake_db.save_session("session:empty-hist", "user-1", "proj-1")
    fake_db.save_message("session:empty-hist", "user", "hi")

    app = _build_chat_app(fake_session, fake_db, chat_svc=_stream_svc())
    client = TestClient(app)

    resp = client.delete("/chat/history/empty-hist", headers=HEADERS)
    assert resp.status_code == 200


# ── POST /chat/stream — repo_id != None path (resolves full name) ─────────────
def test_chat_stream_with_repo_id_resolves_fullname():
    fake_session = FakeSessionService()
    fake_session._sessions["session:repo-test"] = {
        "session_id": "session:repo-test",
        "user_id": "user-1",
        "project_id": "proj-1",
    }
    fake_session._history["session:repo-test"] = []

    fake_db = FakeDB()
    fake_db._repos["repo-42"] = {"id": "repo-42", "project_id": "proj-1",
                                  "full_name": "owner/my-repo"}
    fake_db.get_repo_fullname = lambda rid: "owner/my-repo"

    app = _build_chat_app(fake_session, fake_db,
                          fake_mcp=FakeMCPClient(), chat_svc=_stream_svc())
    client = TestClient(app)

    payload = {
        "query": "What does login do?",
        "user_id": "user-1",
        "project_id": "proj-1",
        "repo_id": "repo-42",
        "session_id": "session:repo-test",
        "think": False,
        "return_context": False,
    }
    resp = client.post("/chat/stream", json=payload, headers=HEADERS)
    assert resp.status_code == 200


# ── POST /chat/stream — repo_id = "all" → converts to "None" ─────────────────
def test_chat_stream_repo_id_all_converted():
    fake_session = FakeSessionService()
    fake_session._sessions["session:all-test"] = {
        "session_id": "session:all-test",
        "user_id": "user-1",
        "project_id": "proj-1",
    }
    fake_session._history["session:all-test"] = []

    fake_db = FakeDB()
    app = _build_chat_app(fake_session, fake_db,
                          fake_mcp=FakeMCPClient(), chat_svc=_stream_svc())
    client = TestClient(app)

    payload = {
        "query": "all repos query",
        "user_id": "user-1",
        "project_id": "proj-1",
        "repo_id": "all",
        "session_id": "session:all-test",
        "think": False,
        "return_context": False,
    }
    resp = client.post("/chat/stream", json=payload, headers=HEADERS)
    assert resp.status_code == 200


# ── GET /health/detailed ──────────────────────────────────────────────────────
def test_health_detailed():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api.routes.health import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    resp = client.get("/health/detailed")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ── GET /sessions/project/{id} ────────────────────────────────────────────────
def test_get_sessions_by_project():
    from app.api.routes.sessions import router as sessions_router
    from app.api import dependencies
    from app.core.auth import get_current_user
    from fastapi import Request as FR

    fake_db = FakeDB()
    fake_db.save_session("s1", "user-1", "proj-1")
    fake_db._sessions["s1"]["repo_id"] = "r1"

    app = FastAPI()
    app.include_router(sessions_router)
    app.add_exception_handler(ChatbotException, chatbot_exception_handler)

    app.dependency_overrides[dependencies.get_postgresql_db] = lambda: fake_db

    async def _fake_current_user(request: FR):
        from app.core.auth import get_token_from_request, verify_token
        token = get_token_from_request(request)
        return verify_token(token)

    app.dependency_overrides[get_current_user] = _fake_current_user

    client = TestClient(app)
    resp = client.get(
        "/sessions/project/proj-1",
        headers=HEADERS,
    )
    assert resp.status_code == 200


# ── Reranker extra — empty candidates + skipped nodes ─────────────────────────
def test_rerank_nodes_empty_candidates():
    from app.mcp.tools.reranker import register
    from unittest.mock import MagicMock, patch

    mock_reranker = MagicMock()
    mock_kg = MagicMock()
    mock_kg.query.return_value = []

    mock_settings = MagicMock()
    mock_settings.get_reranker.return_value = mock_reranker
    mock_settings.get_knowledge_graph.return_value = mock_kg

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.reranker.get_settings", return_value=mock_settings):
        register(mcp)
        result = registered["rerank_nodes"](
            query="test", candidate_uris=["u1"], top_n=5, repo_id="r1"
        )
    assert result["status"] == "fail"
    assert "No nodes" in result["error"]


def test_rerank_nodes_invalid_kind_skipped():
    from app.mcp.tools.reranker import register
    from unittest.mock import MagicMock, patch

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []
    mock_kg = MagicMock()
    # Return nodes with invalid kind
    mock_kg.query.return_value = [
        {"uri": "u1", "name": "n", "kind": "INVALID_KIND",
         "file_path": "f.py", "summary_purpose": "p",
         "summary_feature_domain": "d", "code_snippet": None}
    ]

    mock_settings = MagicMock()
    mock_settings.get_reranker.return_value = mock_reranker
    mock_settings.get_knowledge_graph.return_value = mock_kg

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.reranker.get_settings", return_value=mock_settings):
        register(mcp)
        result = registered["rerank_nodes"](
            query="test", candidate_uris=["u1"], top_n=5, repo_id="r1"
        )
    assert result["status"] == "fail"
    assert "skipped" in result or "No valid" in result.get("error", "")


# ── mcp/tools/embedding.py — similarity tool ─────────────────────────────────
def test_similarity_tool():
    import numpy as np
    from app.mcp.tools.embedding import register
    from unittest.mock import MagicMock, patch

    mock_model = MagicMock()
    mock_model.encode.side_effect = lambda text: [0.5] * 10
    mock_model.model_name = "test-model"

    mock_settings = MagicMock()
    mock_settings.get_embed_model.return_value = mock_model

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.embedding.get_settings", return_value=mock_settings):
        register(mcp)
        result = registered["similarity"](texta="hello", textb="hello")

    assert result["status"] == "pass"
    assert "similarity" in result
    assert result["is_similar"] == True or result["is_similar"]  # same vector = similarity 1.0
