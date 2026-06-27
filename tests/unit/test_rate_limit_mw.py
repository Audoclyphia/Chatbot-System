"""
Coverage boost for app/middleware/rate_limit.py
Tests the full dispatch path including rate-limit hit.
"""
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


def _build_rate_limit_app(fake_redis):
    """
    Build a minimal Starlette app wrapped with RateLimitMiddleware
    backed by fakeredis.
    """
    import fakeredis
    import fakeredis.aioredis as fr_async
    from fastapi import FastAPI
    from app.middleware.rate_limit import RateLimitMiddleware

    # Patch RedisCaching so the middleware gets our fake_redis
    mock_cache = MagicMock()
    mock_cache.redis_client = fake_redis

    with patch("app.middleware.rate_limit.RedisCaching", return_value=mock_cache):
        app = FastAPI()

        @app.get("/chat/test")
        async def chat_endpoint():
            return {"ok": True}

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        app.add_middleware(RateLimitMiddleware, redis=None)
        return app


@pytest.fixture
def isolated_redis():
    import fakeredis
    import fakeredis.aioredis as fr_async
    server = fakeredis.FakeServer()
    return fr_async.FakeRedis(server=server, decode_responses=True)


# ── rate limiting disabled ────────────────────────────────────────────────────
def test_rate_limit_disabled_passes_through(monkeypatch, isolated_redis):
    monkeypatch.setenv("ENABLE_RATE_LIMIT", "false")
    from fastapi.testclient import TestClient
    app = _build_rate_limit_app(isolated_redis)
    client = TestClient(app)
    resp = client.get("/chat/test")
    assert resp.status_code == 200


# ── non-chat path skipped ─────────────────────────────────────────────────────
def test_rate_limit_non_chat_path_not_limited(monkeypatch, isolated_redis):
    monkeypatch.setenv("ENABLE_RATE_LIMIT", "true")
    from fastapi.testclient import TestClient
    app = _build_rate_limit_app(isolated_redis)
    client = TestClient(app)
    for _ in range(15):
        resp = client.get("/health")
        assert resp.status_code == 200


# ── under limit — headers present ────────────────────────────────────────────
def test_rate_limit_under_limit_adds_headers(monkeypatch, isolated_redis):
    monkeypatch.setenv("ENABLE_RATE_LIMIT", "true")
    from fastapi.testclient import TestClient
    app = _build_rate_limit_app(isolated_redis)
    client = TestClient(app)
    resp = client.get("/chat/test", headers={"X-User-ID": "user-rl-1"})
    assert resp.status_code == 200
    assert "x-ratelimit-limit" in resp.headers
    assert "x-ratelimit-remaining" in resp.headers


# ── over limit — 429 response ─────────────────────────────────────────────────
def test_rate_limit_exceeded_returns_429(monkeypatch):
    """Test that exceeding the rate limit returns 429."""
    monkeypatch.setenv("ENABLE_RATE_LIMIT", "true")

    import fakeredis
    import fakeredis.aioredis as fr_async
    from app.middleware.rate_limit import RateLimitMiddleware, RATE_LIMIT_REQUESTS
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    server = fakeredis.FakeServer()
    fake_r = fr_async.FakeRedis(server=server, decode_responses=True)
    mock_cache = MagicMock()
    mock_cache.redis_client = fake_r

    # We need to make `incr` return > RATE_LIMIT_REQUESTS synchronously.
    # Replace the async redis client methods with ones that return the right values.
    incr_calls = {"n": 0}

    async def _fake_incr(key):
        incr_calls["n"] += 1
        return RATE_LIMIT_REQUESTS + 1  # already over limit

    async def _fake_expire(key, ttl):
        pass

    async def _fake_ttl(key):
        return 30

    mock_cache.redis_client.incr = _fake_incr
    mock_cache.redis_client.expire = _fake_expire
    mock_cache.redis_client.ttl = _fake_ttl

    with patch("app.middleware.rate_limit.RedisCaching", return_value=mock_cache):
        app = FastAPI()

        @app.get("/chat/test")
        async def chat_endpoint():
            return {"ok": True}

        app.add_middleware(RateLimitMiddleware, redis=None)

        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/chat/test", headers={"X-User-ID": "test-user-429"})

    assert resp.status_code == 429
    body = resp.json()
    assert body["error"] == "rate_limit_exceeded"
