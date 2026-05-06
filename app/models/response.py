from pydantic import BaseModel
from typing import List, Dict

class ChunkStream(BaseModel):
    chunks: str
    type: str

class Response(BaseModel):
    chunks: List[ChunkStream]
    session_id: str
    project_id: str
    user_id: str
    chat_response: str


class Chunk(BaseModel):
    text: str
    metadata: Dict
