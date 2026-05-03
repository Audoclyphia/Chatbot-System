from pydantic import BaseModel

class ChatRequest(BaseModel):
    query: str
    user_id: str
    project_id: str
    session_id: str
    think: bool