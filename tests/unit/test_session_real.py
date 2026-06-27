"""
Tests for the real SessionService class (not the fake) to boost session.py coverage.
Uses fakeredis to avoid a live Redis connection.
"""
import os
import pytest

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

from tests.conftest import FakeDB


def _make_session_service(fake_redis):
    """Create a real SessionService whose RedisCaching is backed by fakeredis."""
    from app.services.caching.redis import RedisCaching
    from app.services.session import SessionService

    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300
    cache.history_max_messages = 20
    cache.history_max_turns = 50

    svc = SessionService.__new__(SessionService)
    svc.redis_caching = cache
    return svc


@pytest.fixture
def fake_redis():
    try:
        import fakeredis
        import fakeredis.aioredis as fr
        # Use a fresh server per test to avoid cross-test state pollution
        server = fakeredis.FakeServer()
        return fr.FakeRedis(server=server, decode_responses=True)
    except ImportError:
        pytest.skip("fakeredis not installed")


@pytest.mark.asyncio
async def test_real_session_create_and_get(fake_redis):
    """create_session → get_session roundtrip via real SessionService."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]

    fetched = await svc.get_session(sid)
    assert fetched["user_id"] == "u1"
    assert fetched["project_id"] == "p1"


@pytest.mark.asyncio
async def test_real_session_add_turn_and_get_history(fake_redis):
    """add_turn + get_history roundtrip via real SessionService."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]

    await svc.add_turn(sid, "What is login?", "It handles auth.")
    history = await svc.get_history(sid)

    assert len(history) == 2
    assert history[0]["content"] == "What is login?"
    assert history[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_real_session_persist_and_rehydrate(fake_redis):
    """persist_session writes to DB; rehydrate_session loads it back."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await svc.add_turn(sid, "q1", "a1")

    db = FakeDB()
    await svc.persist_session(sid, db)

    assert db.get_session(sid) is not None
    msgs = db.get_history_messages(sid)
    assert len(msgs) == 2

    # Simulate expired session — remove session key AND history key from Redis
    await fake_redis.delete(sid)
    await fake_redis.delete(f"{sid}:history")

    # Rehydrate using the same service (history key was cleared)
    await svc.rehydrate_session(sid, "u1", "p1", db, limit=20)

    history = await svc.get_history(sid)
    assert len(history) == 2


@pytest.mark.asyncio
async def test_real_session_set_title(fake_redis):
    """set_session_title updates the session title in Redis and DB."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    db = FakeDB()
    db.save_session(sid, "u1", "p1")

    await svc.set_session_title(sid, "My Chat Title", db=db)

    session_data = await svc.get_session(sid)
    assert session_data.get("title") == "My Chat Title"
    assert db._sessions[sid]["title"] == "My Chat Title"


@pytest.mark.asyncio
async def test_real_session_delete_chat(fake_redis):
    """delete_chat removes session from Redis and DB."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await svc.add_turn(sid, "q", "a")

    db = FakeDB()
    db.save_session(sid, "u1", "p1")

    await svc.delete_chat(sid, user_id="u1", db=db)

    session_data = await svc.get_session(sid)
    assert session_data == {}


@pytest.mark.asyncio
async def test_real_session_get_sessions_by_user(fake_redis):
    """get_sessions_by_user returns all sessions for a user."""
    svc = _make_session_service(fake_redis)
    await svc.create_session("u1", "p1", "r1")
    await svc.create_session("u1", "p1", "r2")
    await svc.create_session("u2", "p1", "r1")

    sessions = await svc.get_sessions_by_user("u1")
    assert len(sessions) == 2
    assert all(s["user_id"] == "u1" for s in sessions)


@pytest.mark.asyncio
async def test_real_session_get_session_data(fake_redis):
    """get_session_data returns session + history."""
    svc = _make_session_service(fake_redis)
    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await svc.add_turn(sid, "hello", "hi")

    session_data = await svc.get_session_data(sid)
    assert "history" in session_data
    assert len(session_data["history"]) == 2


@pytest.mark.asyncio
async def test_real_session_sweep_expiring(fake_redis):
    """sweep_expiring_sessions persists and cleans up expiring sessions."""
    svc = _make_session_service(fake_redis)
    svc.redis_caching.session_ttl_seconds = 2  # Short TTL

    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await svc.add_turn(sid, "q", "a")

    db = FakeDB()
    # Set a very short TTL so the session looks about-to-expire
    await fake_redis.expire(sid, 1)

    await svc.sweep_expiring_sessions(db, persist_before_expiry_seconds=2)

    # The session should have been persisted
    assert db.get_session(sid) is not None
