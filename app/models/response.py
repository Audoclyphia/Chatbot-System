from pydantic import BaseModel
from typing import List, Dict

class Response(BaseModel):
    chunks: List[str]
    session_id: str
    project_id: str
    user_id: str


class Chunk(BaseModel):
    text: str
    metadata: Dict