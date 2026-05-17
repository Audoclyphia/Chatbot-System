from pydantic import BaseModel
from typing import List, Dict, Optional

class ChunkStream(BaseModel):
    content: str
    type: str
    session_id: Optional[str] = None
    error: Optional[str] = None

class Response(BaseModel):
    chunks: List[ChunkStream]
    session_id: str
    project_id: str
    user_id: str
    chat_response: str