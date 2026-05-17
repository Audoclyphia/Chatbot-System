import os

from .base import RelationalDBBase
from supabase import create_client, Client
from typing import Dict, Any
from datetime import datetime

class PostgreSQLDB(RelationalDBBase):
    _instance = None

    @classmethod
    def get_client(cls) -> Client:
        if cls._instance is None:
            url = os.getenv("SUPABASE_POSTGRES_PROJECT_URL")
            service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
            anon_key = os.getenv("SUPABASE_ANON_KEY")

            url = url.strip() if url else None
            service_role_key = service_role_key.strip() if service_role_key else None
            anon_key = anon_key.strip() if anon_key else None

            if not url:
                raise ValueError(
                    "Missing required Supabase configuration: "
                    "SUPABASE_POSTGRES_PROJECT_URL must be set."
                )

            key = service_role_key or anon_key
            if not key:
                raise ValueError(
                    "Missing required Supabase configuration: set either "
                    "SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY."
                )
            cls._instance = create_client(url, key)
        return cls._instance

    @classmethod
    def table(cls, table_name: str):
        client = cls.get_client()
        return client.table(table_name)

    @staticmethod
    def _normalize_session_id(session_id: str) -> str:
        if session_id and session_id.startswith("session:"):
            return session_id.split(":", 1)[1]
        return session_id
    
    def execute_query(self, query: str, params: dict = None):
        client = self.get_client()
        return client.postgrest.rpc(query, params or {}).execute()
    
    def get_session(self, session_id: str) -> Dict[str, Any]:
        session_id = self._normalize_session_id(session_id)
        response = self.table("chatbot_sessions").select("*").eq("id", session_id).execute()
        return response.data[0] if response.data else None

    def get_history_messages(self, session_id: str, limit: int | None = None) -> Dict[str, Any]:
        session_id = self._normalize_session_id(session_id)
        base_query = (
            self.table("chatbot_messages")
            .select("*")
            .eq("session_id", session_id)
        )
        if limit and limit > 0:
            response = (
                base_query
                .order("created_at", desc=True)
                .limit(limit)
                .execute()
            )
            data = response.data if response.data else []
            return list(reversed(data))
        response = base_query.order("created_at", desc=False).execute()
        return response.data if response.data else []
    
    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        created_at: str | None = None,
        metadata: Dict[str, Any] | None = None,
    ):
        session_id = self._normalize_session_id(session_id)
        self.table("chatbot_messages").insert({
            "session_id": session_id,
            "role": role,
            "content": content,
            "created_at": created_at or datetime.now().isoformat(),
            "metadata": metadata or {},
        }).execute()

    def save_session(
        self,
        session_id: str,
        user_id: str = None,
        project_id: str = None,
        repo_id: str = None,
        title: str = None,
    ):
        session_id = self._normalize_session_id(session_id)
        self.table("chatbot_sessions").insert({
            "id": session_id,
            "created_at": datetime.now().isoformat(),
            "user_id": user_id,
            "project_id": project_id,
            "repo_id": repo_id,
            "title": title,
        }).execute()

    def update_session_title(self, session_id: str, title: str) -> None:
        session_id = self._normalize_session_id(session_id)
        self.table("chatbot_sessions").update({"title": title}).eq("id", session_id).execute()

    def delete_chat(self, session_id: str):
        session_id = self._normalize_session_id(session_id)
        self.table("chatbot_messages").delete().eq("session_id", session_id).execute()
        self.table("chatbot_sessions").delete().eq("id", session_id).execute()

    def get_chat_sessions(self, user_id: str) -> list:
        response = self.table("chatbot_sessions").select("*").eq("user_id", user_id).execute()
        return response.data if response.data else []

    def get_chat_sessions_by_project(self, user_id: str, project_id: str, repo_id: str | None = None) -> list:
        if repo_id:
            response = (
                self.table("chatbot_sessions")
                .select("*")
                .eq("user_id", user_id)
                .eq("project_id", project_id)
                .eq("repo_id", repo_id)
                .execute()
            )
        else:
            response = (
                self.table("chatbot_sessions")
                .select("*")
                .eq("user_id", user_id)
                .eq("project_id", project_id)
                .execute()
            )
        return response.data if response.data else []

    def get_repo_fullname(self, repo_id: str | None) -> str | None:
        if not repo_id or repo_id == "all":
            return None
        response = self.table("repositories").select("full_name").eq("id", repo_id).maybe_single().execute()
        return response.data["full_name"] if response.data else None
