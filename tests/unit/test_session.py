"""
Tests 22-26: services/session.py + services/caching/redis.py using fakeredis.
"""
import os
import pytest
import pytest_asyncio

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

from tests.conftest import FakeDB, FakeSessionService


# ── Test 22 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_add_turn_and_get_history_roundtrip():
    """add_turn + get_history roundtrip stores and retrieves messages."""
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]

    await session.add_turn(sid, "hello", "hi there")

    history = await session.get_history(sid)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "hi there"


# ── Test 23 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_history_limit_messages():
    """get_history respects the limit_messages parameter."""
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]

    # Add 3 turns (6 messages)
    for i in range(3):
        await session.add_turn(sid, f"q{i}", f"a{i}")

    history = await session.get_history(sid, limit_messages=4)
    assert len(history) == 4


# ── Test 24 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cache_miss_rehydrate_loads_from_db():
    """Cache miss → rehydrate_session loads messages from FakeDB into session."""
    db = FakeDB()
    db.save_session("session:xyz", "u1", "p1")
    db.save_message("session:xyz", "user", "old question")
    db.save_message("session:xyz", "assistant", "old answer")

    session = FakeSessionService()
    # session:xyz not in Redis (empty session store)
    assert await session.get_session("session:xyz") is None

    await session.rehydrate_session("session:xyz", "u1", "p1", db, limit=20)

    history = await session.get_history("session:xyz")
    assert len(history) == 2
    assert history[0]["content"] == "old question"


# ── Test 25 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_persist_session_writes_to_db():
    """persist_session writes session + messages to FakeDB."""
    session = FakeSessionService()
    data = await session.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await session.add_turn(sid, "q1", "a1")

    db = FakeDB()
    await session.persist_session(sid, db)

    assert db.get_session(sid) is not None
    msgs = db.get_history_messages(sid)
    assert len(msgs) >= 2


# ── Test 26 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_redis_session_hash_set_get_ttl(monkeypatch):
    """Redis session hash set/get/TTL refresh using fakeredis."""
    try:
        import fakeredis
        import fakeredis.aioredis as fakeredis_async
        fake_redis = fakeredis_async.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)
    except ImportError:
        pytest.skip("fakeredis not installed")

    from app.services.caching.redis import RedisCaching
    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300

    sid = "session:test-123"
    data = {"session_id": sid, "user_id": "u1", "project_id": "p1"}

    await cache.create_session(sid, data)

    retrieved = await cache.get_session(sid)
    assert retrieved.get("user_id") == "u1"

    ttl = await cache.get_ttl(sid)
    assert ttl > 0
