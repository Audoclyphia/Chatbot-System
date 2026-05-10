import uuid
from app.services.caching.redis import RedisCaching

class SessionService:
    def __init__(self):
        self.redis_caching = RedisCaching()

    async def create_session(self, user_id: str, project_id: str):
        # Generate a unique ID for every new chat
        session_id = f"session:{uuid.uuid4().hex}"
        data = {
            "session_id": session_id,
            "user_id": user_id, 
            "project_id": project_id
        }
        await self.redis_caching.create_session(session_id, data)
        return data

    async def get_session(self, session_id: str):
        return await self.redis_caching.get_session(session_id)

    async def delete_session(self, session_id: str):
        await self.redis_caching.delete_session(session_id)

    async def get_history(self, session_id: str, limit_messages: int | None = None):
        return await self.redis_caching.get_history(session_id, limit_messages=limit_messages)

    async def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        await self.redis_caching.add_turn(session_id, user_msg, assistant_msg)

    async def get_sessions_by_user(self, user_id: str):
        return await self.redis_caching.get_sessions_by_user(user_id)

