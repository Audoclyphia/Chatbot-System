import os
from typing import Any, List

from .base import EmbeddingBase
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedding(EmbeddingBase):
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        self.model = SentenceTransformer(self.model_name)

    def encode(self, text: str) -> List[float]:
        """Encode text into an embedding vector."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()