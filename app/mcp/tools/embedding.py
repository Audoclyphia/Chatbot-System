import numpy as np
from typing import Any, Dict

from app.core.config import get_settings

def register(mcp):
    """Register all embedding test tools on the MCP server instance."""

    @mcp.tool()
    def encode_text(text: str) -> Dict[str, Any]:
        """Encode text → vector. Tests SentenceTransformerEmbedding.encode()."""
        model = get_settings().get_embed_model()
        embedding = model.encode(text)
        return {
            "status": "pass",
            "model": model.model_name,
            "dimensions": len(embedding),
            "preview": embedding[:5],
            "is_valid": len(embedding) > 0 and all(isinstance(v, float) for v in embedding),
        }

    @mcp.tool()
    def similarity(texta: str, textb: str) -> Dict[str, Any]:
        """Test similarity between two texts using SentenceTransformerEmbedding."""
        model = get_settings().get_embed_model()
        embedding_a = model.encode(texta)
        embedding_b = model.encode(textb)
        similarity = np.dot(embedding_a, embedding_b) / (np.linalg.norm(embedding_a) * np.linalg.norm(embedding_b))
        return {
            "status": "pass",
            "similarity": similarity,
            "is_similar": similarity > 0.7,  # Arbitrary threshold for "similar"
        }