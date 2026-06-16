from pydantic import BaseModel
from typing import Optional

class ChatRequest(BaseModel):
    query: str
    user_id: str
    project_id: str
    repo_id: Optional[str] = None
    session_id: Optional[str] = None
    think: bool
    return_context: bool = True

class SessionRequest(BaseModel):
    user_id: str
    project_id: str
    repo_id: Optional[str] = None