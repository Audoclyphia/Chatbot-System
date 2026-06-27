"""
E2E conftest — builds a fully-wired FastAPI app that exercises the real
lifespan (session sweeper, exception handlers, middleware) but stubs out
every external I/O boundary so no live services are needed.

Patches applied
---------------
1. RedisCaching.redis_client   → fakeredis (in-process)
2. RateLimitMiddleware Redis   → fakeredis  
3. app.dependency_overrides    → FakeDB, FakeMCPClient, mock KG (FastAPI DI)
4. validators._get_db          → lambda returning FakeDB
5. mcp_client (app.main)       → FakeMCPClient (no subprocess)
6. LLM                         → MockLLM  (MOCK_LLM=true env var)
"""
import os
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import fakeredis
import fakeredis.aioredis as fakeredis_async

# ── Env before any app import ─────────────────────────────────────────────────
os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"
os.environ["ENABLE_RATE_LIMIT"] = "false"
os.environ["PRELOAD_EMBEDDING_MODEL"] = "0"
os.environ["SESSION_SWEEP_INTERVAL_SECONDS"] = "3600"
os.environ["SESSION_TTL_SECONDS"] = "3600"

from asgi_lifespan import LifespanManager
from httpx import AsyncClient, ASGITransport

from tests.conftest import make_jwt, FakeDB, FakeMCPClient

# ── Seed constants ────────────────────────────────────────────────────────────
E2E_USER_ID    = "e2e-user-001"
E2E_PROJECT_ID = "e2e-project-001"
E2E_REPO_ID    = "e2e-repo-001"


def _make_fake_mcp():
    return FakeMCPClient(
        tool_responses={
            "scope_check":           {"decision": "ALLOWED", "reason": "repo-scoped"},
            "query_reformulator":    {"status": "success", "rewritten_query": "What does login do?"},
            "get_cluster_summaries": {"status": "pass", "clusters": []},
            "vector_search": {
                "status": "pass",
                "results": [{
                    "uri":             f"repo://{E2E_REPO_ID}/auth.py#login",
                    "name":            "login",
                    "kind":            "FUNCTION",
                    "file_path":       "auth.py",
                    "score":           0.92,
                    "summary_purpose": "Handles user login",
                    "code_snippet":    "def login(): pass",
                }],
            },
            "format_kg_context": {
                "kg_context": "### [1] login (FUNCTION)  | score: 0.92"
            },
            "get_related_nodes": {"status": "pass", "related_nodes": []},
            "rerank_nodes": {
                "status": "pass",
                "results": [{
                    "uri":      f"repo://{E2E_REPO_ID}/auth.py#login",
                    "name":     "login",
                    "kind":     "FUNCTION",
                    "file_path": "auth.py",
                    "score":    0.92,
                }],
            },
        }
    )


# ── Session-scoped fake Redis server ─────────────────────────────────────────
@pytest.fixture(scope="session")
def fake_redis_server():
    return fakeredis.FakeServer()


# ── Session-scoped pre-seeded FakeDB ─────────────────────────────────────────
@pytest.fixture(scope="session")
def e2e_db():
    db = FakeDB()
    db.seed_project(E2E_PROJECT_ID, E2E_USER_ID)
    db.seed_repo(E2E_REPO_ID, E2E_PROJECT_ID)
    db._repos[E2E_REPO_ID]["full_name"] = "e2e-owner/e2e-repo"
    db._repos[E2E_REPO_ID]["id"] = E2E_REPO_ID
    return db


# ── Main E2E client fixture ───────────────────────────────────────────────────
@pytest_asyncio.fixture
async def e2e_client(fake_redis_server, e2e_db, monkeypatch):
    """
    Yield an httpx AsyncClient pointed at the real FastAPI app with
    the real lifespan, but every external service is faked.
    """

    # ── 1. Fakeredis for RedisCaching (session service) ───────────────────────
    fake_redis = fakeredis_async.FakeRedis(
        server=fake_redis_server, decode_responses=True
    )
    monkeypatch.setattr("app.services.caching.redis.Redis", lambda **kw: fake_redis)

    # ── 2. Fakeredis for RateLimitMiddleware ──────────────────────────────────
    #    Rate limiting is disabled (ENABLE_RATE_LIMIT=false) so middleware
    #    fast-paths, but it still creates a RedisCaching() in __init__.
    mock_cache = MagicMock()
    mock_cache.redis_client = fake_redis
    monkeypatch.setattr("app.middleware.rate_limit.RedisCaching",
                        lambda: mock_cache)

    # ── 3. Patch Settings.get_db (used by lifespan sweep loop) ───────────────
    import app.core.config as cfg_mod
    monkeypatch.setattr(cfg_mod.Settings, "get_db",
                        staticmethod(lambda: e2e_db))

    # ── 4. Patch the module-level mcp_client + main module binding ────────────
    #    app/main.py imports `mcp_client` from app.api.dependencies at module
    #    level. We replace it with a FakeMCPClient that has connect_stdio /
    #    disconnect as no-ops and returns scripted tool results.
    import app.api.dependencies as deps
    import app.main as main_mod

    fake_mcp = _make_fake_mcp()
    monkeypatch.setattr(deps, "mcp_client", fake_mcp)
    monkeypatch.setattr(main_mod, "mcp_client", fake_mcp)

    # ── 5. Mock Neo4j ─────────────────────────────────────────────────────────
    kg_mock = MagicMock()
    kg_mock.set_repo_id    = MagicMock()
    kg_mock.set_project_id = MagicMock()
    kg_mock.query.return_value = []
    monkeypatch.setattr(deps, "Neo4jKnowledgeGraph", lambda **kw: kg_mock)
    monkeypatch.setattr(cfg_mod.Settings, "get_knowledge_graph",
                        lambda self: kg_mock)

    # ── 6. FastAPI dependency_overrides (for per-request DB injection) ─────────
    #    This is the canonical FastAPI mechanism — it fires for every request
    #    and replaces what Depends() returns, including sub-dependencies.
    from app.main import app
    from app.core.validators import validate_chat_request
    from app.core.auth import get_current_user
    from fastapi import Request as FRequest

    # Override get_postgresql_db everywhere it is injected by FastAPI
    app.dependency_overrides[deps.get_postgresql_db] = lambda: e2e_db
    app.dependency_overrides[deps.get_mcp_client]    = lambda: fake_mcp
    app.dependency_overrides[deps.get_knowledge_graph] = lambda: kg_mock

    # Override validate_chat_request with a no-arg bypass.
    # FastAPI will call our function, which returns a valid payload dict.
    # The JWT is still verified by get_current_user (overridden below).
    async def _bypass_validate():
        return {"sub": E2E_USER_ID}

    async def _fake_current_user(request: FRequest):
        from app.core.auth import get_token_from_request, verify_token
        token = get_token_from_request(request)
        return verify_token(token)

    app.dependency_overrides[validate_chat_request] = _bypass_validate
    app.dependency_overrides[get_current_user]      = _fake_current_user

    # ── 7. Run lifespan + yield client ────────────────────────────────────────
    try:
        async with LifespanManager(app, startup_timeout=15, shutdown_timeout=5) as mgr:
            transport = ASGITransport(app=mgr.app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                yield client
    finally:
        # Always clean up dependency overrides so other tests are not affected
        app.dependency_overrides.clear()
