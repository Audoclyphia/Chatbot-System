import uuid
from typing import Optional

from app.services.caching.redis import RedisCaching
from app.db.relational_db.postgresql import PostgreSQLDB

class SessionService:
    def __init__(self):
        self.redis_caching = RedisCaching()

    async def create_session(self, user_id: str, project_id: str, repo_id: str):
        # Generate a unique ID for every new chat
        session_id = f"session:{str(uuid.uuid4())}"
        data = {
            "session_id": session_id,
            "user_id": user_id, 
            "project_id": project_id,
            "repo_id": repo_id
        }
        await self.redis_caching.create_session(session_id, data)
        return data

    async def get_session(self, session_id: str):
        return await self.redis_caching.get_session(session_id)
    
    async def get_session_data(self, session_id: str):
        return await self.redis_caching.get_session_data(session_id)

    async def set_session_title(
        self,
        session_id: str,
        title: str,
        db: Optional[PostgreSQLDB] = None,
    ):
        await self.redis_caching.set_session_title(session_id, title)
        # if db:
        #     db.update_session_title(session_id, title)

    async def rehydrate_session(self, session_id: str, user_id: str, project_id: str, db: PostgreSQLDB, limit: int = None):
        """Rehydrate a session from DB into Redis if it was deleted or expired."""
        data = {
            "session_id": session_id,
            "user_id": user_id, 
            "project_id": project_id,
        }
        await self.redis_caching.create_session(session_id, data)
        
        db_history = db.get_history_messages(session_id, limit=limit)
        if db_history:
            await self.redis_caching.rehydrate_history(session_id, db_history)

    async def delete_session(self, session_id: str, user_id: Optional[str] = None, db: Optional[PostgreSQLDB] = None):
        if db:
            await self.persist_session(session_id, db)

        await self.redis_caching.delete_session(session_id, user_id=user_id)

    async def delete_chat(self, session_id: str, user_id: Optional[str] = None, db: Optional[PostgreSQLDB] = None):
        await self.redis_caching.delete_session(session_id, user_id=user_id)
        if db:
            db.delete_chat(session_id)

    async def persist_session(self, session_id: str, db: PostgreSQLDB):
        session_data = await self.redis_caching.get_session(session_id)
        history = await self.redis_caching.get_history(session_id, limit_messages=0)

        if session_data and not db.get_session(session_id):
            db.save_session(
                session_id,
                user_id=session_data.get("user_id"),
                project_id=session_data.get("project_id"),
                repo_id=session_data.get("repo_id"),
                title=session_data.get("title"),
            )

        if history:
            existing = {
                item.get("metadata", {}).get("id")
                for item in (db.get_history_messages(session_id) or [])
                if item.get("metadata") and item.get("metadata").get("id")
            }
            for item in history:
                message_id = item.get("id")
                role = item.get("role")
                content = item.get("content")
                created_at = item.get("created_at")
                metadata = {"id": message_id} if message_id else {}
                if role and content is not None and (not message_id or message_id not in existing):
                    db.save_message(session_id, role, content, created_at=created_at, metadata=metadata)

    async def sweep_expiring_sessions(
        self,
        db: PostgreSQLDB,
        persist_before_expiry_seconds: int = 60,
    ):
        effective_threshold = min(
            persist_before_expiry_seconds,
            max(1, self.redis_caching.session_ttl_seconds - 1),
        )
        session_keys = await self.redis_caching.list_sessions()
        for session_id in session_keys:
            ttl = await self.redis_caching.get_ttl(session_id)
            if ttl == -2 or ttl == -1:
                continue
            if ttl <= effective_threshold:
                await self.persist_session(session_id, db)
            if ttl <= 1:
                await self.redis_caching.delete_session(session_id)

    async def get_history(self, session_id: str, limit_messages: int | None = None):
        if not session_id:
            return []
        return await self.redis_caching.get_history(session_id, limit_messages=limit_messages)

    async def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        if not session_id:
            return
        await self.redis_caching.add_turn(session_id, user_msg, assistant_msg)

    async def get_sessions_by_user(self, user_id: str):
        return await self.redis_caching.get_sessions_by_user(user_id)

