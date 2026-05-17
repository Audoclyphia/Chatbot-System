from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from dotenv import load_dotenv
from functools import lru_cache
from typing import TYPE_CHECKING, Optional
from typing import List
import os
from app.models.repository import Repository

# Only import for type hints, not at runtime (avoids chromadb loading)
if TYPE_CHECKING:
    from app.services.llm.base import LLMBase
    from app.services.embedding.base import EmbeddingBase
    from app.db.knowledge_graph.base import KnowledgeGraphBase


# Load .env file before settings are initialized
load_dotenv()

class Settings(BaseSettings):
    """Main application settings."""
    
    # Lazy-loaded services
    _llm_model: Optional["LLMBase"] = None
    _embed_model: Optional["EmbeddingBase"] = None
    _knowledge_graph: Optional["KnowledgeGraphBase"] = None

    repository: Optional[Repository] = None

    # Chat/session history controls
    history_max_messages: int = Field(default=20, alias="HISTORY_MAX_MESSAGES")
    history_max_turns: int = Field(default=50, alias="HISTORY_MAX_TURNS")
    session_ttl_seconds: int = Field(default=3600, alias="SESSION_TTL_SECONDS")
    session_sweep_interval_seconds: int = Field(
        default=60,
        alias="SESSION_SWEEP_INTERVAL_SECONDS",
    )
    # Hugging Face models (comma-separated in env or list)
    # huggingface_models: List[str] = Field(default_factory=lambda: [
    #     "google/flan-t5-small",
    #     "google/flan-t5-base",
    # ])
    
    class Config:
        arbitrary_types_allowed = True
        
    def get_llm(self) -> "LLMBase":
        """Lazy-load LLM service."""
        if self._llm_model is None:
            # from src.services.llm.huggingface import HuggingFace
            # self._llm_model = HuggingFace()
            from app.services.llm.openrouter import OpenRouter
            self._llm_model = OpenRouter()
            # from src.services.llm.gemini import Gemini
            # self._llm_model = Gemini()
        return self._llm_model
    
    def get_embed_model(self) -> "EmbeddingBase":
        """Lazy-load embedding service."""
        if self._embed_model is None:
            from app.services.embedding.sentence_transformer import SentenceTransformerEmbedding
            self._embed_model = SentenceTransformerEmbedding()
        return self._embed_model
    
    def get_knowledge_graph(self) -> "KnowledgeGraphBase":
        """Lazy-load knowledge graph service."""
        if self._knowledge_graph is None:
            from app.db.knowledge_graph.neo4j import Neo4jKnowledgeGraph
            repo_id = self.repository.identifier if self.repository else None
            self._knowledge_graph = Neo4jKnowledgeGraph(repo_id=repo_id)
        return self._knowledge_graph
    
    @staticmethod
    @lru_cache()
    def get_db():
        """Get the appropriate database instance based on configuration."""
        # For example, you could switch between PostgreSQL and another DB here
        from app.db.relational_db.postgresql import PostgreSQLDB
        return PostgreSQLDB()
    
    @staticmethod
    @lru_cache()
    def get_reranker():
        """Return a cached CrossEncoderReranker instance."""
        from app.services.reranker.cross_encoder_reranker import CrossEncoderReranker
        # Reranker model
        RERANKER_MODEL: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
        return CrossEncoderReranker(model_name=RERANKER_MODEL)


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

