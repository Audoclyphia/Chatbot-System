from pydantic import BaseModel
from typing import Optional

class ChatRequest(BaseModel):
    query: str
    user_id: str
    project_id: str
    repo_id: str
    session_id: Optional[str] = None
    think: bool

class SessionRequest(BaseModel):
    user_id: str
    project_id: str
    repo_id: str