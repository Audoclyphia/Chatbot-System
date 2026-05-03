from app.services.mcp_client import MCPClient
from app.core.config import Settings
from typing import AsyncIterator
from app.models.response import ChunkStream

class ChatService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm_model = settings.get_llm()


    async def chat(self, query: str, mcp_client: MCPClient) -> AsyncIterator[ChunkStream]:
        pass    

        # step 1: Guardrail check

        # step 2: Semantic search

        # step 3: Graph expansion

        # step 4: Conditional re-ranking

        # step 5: Context formatting

        # step 6: Session history

        # step 7: Prompt building

        # step 8: LLM Generation

        # step 9: Save to session


        

        