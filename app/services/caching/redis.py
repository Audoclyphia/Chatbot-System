import os, hashlib, json, uuid
from datetime import datetime, timezone
from .base import CachingBase
from redis.asyncio import Redis
from app.core.config import get_settings
from app.core.exceptions import SessionNotFound

class RedisCaching(CachingBase):
    def __init__(self):
        settings = get_settings()
        self.redis_client = Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=os.getenv("REDIS_PORT", 12612), username=os.getenv("REDIS_USERNAME"),
            password=os.getenv("REDIS_PASSWORD"),
            decode_responses=True
            )
        self.history_max_messages = settings.history_max_messages
        self.history_max_turns = settings.history_max_turns
        self.session_ttl_seconds = settings.session_ttl_seconds

    async def create_session(self, session_id: str, data: dict):
        """Create a new session and track it for the user."""
        user_id = data.get("user_id")
        pipe = self.redis_client.pipeline()
        pipe.hset(session_id, mapping=data)
        pipe.expire(session_id, self.session_ttl_seconds)
        
        if user_id:
            key = f"user:{user_id}:sessions"
            score = datetime.now(timezone.utc).timestamp()
            pipe.zadd(key, {session_id: score})
            
            # It should live slightly longer than individual sessions 
            # (e.g., 1 day or 7 days) so inactive users are completely wiped.
            pipe.expire(key, 86400 * 7) 
        
        await pipe.execute()
            
        # Enforce limit of 50 active sessions
        count = await self.redis_client.zcard(key)
        if count > 50:
            to_remove = count - 50
            removed_sessions = await self.redis_client.zrange(key, 0, to_remove - 1)
            if removed_sessions:
                await self.redis_client.zremrangebyrank(key, 0, to_remove - 1)
                for sid in removed_sessions:
                    await self.redis_client.delete(sid, f"{sid}:history")

    async def get_session(self, session_id: str) -> dict:
        """Retrieve session data from Redis."""
        session_data = await self.redis_client.hgetall(session_id)
        return session_data
    
    async def get_session_data(self, session_id: str) -> dict:
        """Get session data along with history."""
        session_data = await self.get_session(session_id)
        if not session_data:
            raise SessionNotFound(f"Session not found {session_id}")
        history = await self.get_history(session_id)
        session_data["history"] = history
        return session_data

    async def set_session_title(self, session_id: str, title: str) -> None:
        """Set a title for a session in Redis."""
        if not session_id or not title:
            return
        pipe = self.redis_client.pipeline()
        pipe.hset(session_id, mapping={"title": title})
        pipe.expire(session_id, self.session_ttl_seconds)
        await pipe.execute()
    
    async def delete_session(self, session_id: str, user_id: str = None):
        """Delete a session from Redis and history."""
        if not user_id:
            session_data = await self.get_session(session_id)
            user_id = session_data.get("user_id") if session_data else None

        await self.redis_client.delete(session_id, f"{session_id}:history")
        
        if user_id:
            await self.redis_client.zrem(f"user:{user_id}:sessions", session_id)
        else:
            # If the session already expired in Redis, look through all user session trackers 
            # to remove this dead reference so it stops showing up in the user's active list.
            async for user_key in self.redis_client.scan_iter(match="user:*:sessions"):
                await self.redis_client.zrem(user_key, session_id)

    async def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        """Add a turn (user and assistant messages) to the session history."""
        if not session_id:
            return
        now = datetime.now(timezone.utc).isoformat()
        user_turn = json.dumps(
            {
                "id": uuid.uuid4().hex,
                "role": "user",
                "content": user_msg,
                "created_at": now,
            }
        )
        assistant_turn = json.dumps(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": assistant_msg,
                "created_at": now,
            }
        )
        key = f"{session_id}:history"

        pipe = self.redis_client.pipeline()
        pipe.rpush(key, user_turn, assistant_turn)
        pipe.expire(session_id, self.session_ttl_seconds)
        pipe.expire(key, self.session_ttl_seconds)

        if self.history_max_turns and self.history_max_turns > 0:
            max_items = self.history_max_turns * 2
            pipe.ltrim(key, -max_items, -1)
        
        await pipe.execute()

    async def get_history(self, session_id: str, limit_messages: int | None = None) -> list:
        """Retrieve the session history from Redis."""
        if not session_id:
            return []
        limit = self.history_max_messages if limit_messages is None else limit_messages
        key = f"{session_id}:history"

        if limit and limit > 0:
            raw_history = await self.redis_client.lrange(key, -limit, -1)
        else:
            raw_history = await self.redis_client.lrange(key, 0, -1)
        return [json.loads(item) for item in raw_history]

    async def rehydrate_history(self, session_id: str, db_history: list):
        """Rehydrate history from DB into Redis."""
        if not session_id or not db_history:
            return
        key = f"{session_id}:history"
        
        items = []
        for msg in db_history:
            item = {
                "id": msg.get("metadata", {}).get("id", uuid.uuid4().hex),
                "role": msg.get("role"),
                "content": msg.get("content"),
                "created_at": msg.get("created_at")
            }
            items.append(json.dumps(item))
            
        if items:
            pipe = self.redis_client.pipeline()
            pipe.rpush(key, *items)
            pipe.expire(key, self.session_ttl_seconds)
            
            if self.history_max_turns and self.history_max_turns > 0:
                max_items = self.history_max_turns * 2
                pipe.ltrim(key, -max_items, -1)
            
            await pipe.execute()

    async def list_sessions(self) -> list[str]:
        """List active session keys (excluding history keys)."""
        session_keys: list[str] = []
        async for key in self.redis_client.scan_iter(match="session:*"):
            if not key.endswith(":history"):
                session_keys.append(key)
        return session_keys

    async def get_ttl(self, key: str) -> int:
        """Return the TTL for a key in seconds."""
        return await self.redis_client.ttl(key)
    
    async def get_sessions_by_user(self, user_id: str) -> list:
        """Retrieve all sessions for a given user."""
        session_ids = await self.redis_client.zrevrange(f"user:{user_id}:sessions", 0, -1)
        sessions = []
        for sid in session_ids:
            data = await self.get_session(sid)
            if data:
                sessions.append(data)
            else:
                # Lazy deletion of expired sessions from the user's set
                await self.redis_client.zrem(f"user:{user_id}:sessions", sid)
        return sessions

    async def cache_result(self, text: str, result: str, expire_seconds: int = 3600):
        """
        Stable hashing for semantic caching.
        """
        key = f"cache:{hashlib.sha256(text.encode()).hexdigest()}"
        
        # Store with an expiration (default 1 hour)
        await self.redis_client.set(key, result, ex=expire_seconds)
        return key