from app.services.reranker.base import RerankerBase
import os
import torch
from sentence_transformers import CrossEncoder
from app.models.internal import Node
from typing import List, Tuple
from FlagEmbedding import FlagLLMReranker

# Maximum character length for individual passage fields and total passage.
# Keeps cross-encoder inference fast on CPU while retaining enough signal.
_MAX_CODE_CHARS = 512
_MAX_PASSAGE_CHARS = 1024


class CrossEncoderReranker(RerankerBase):
    def __init__(self, model_name: str = None):
        self.model_name = os.getenv("RERANKER_MODEL_NAME", model_name or "BAAI/bge-reranker-v2-m3")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(self.model_name, device=device)
        # self.model = FlagLLMReranker(self.model_name, use_fb16=True)

    def rerank(self, query, candidates: List[Node], top_n=5, threshold: float = None) -> List[Tuple[Node, float]]:
        """Rerank candidates based on relevance to the query."""
        if not candidates:
            return []

        pairs = [(query, self._node_to_passage(candidate)) for candidate in candidates]

        # Use a larger batch size for faster inference
        batch_size = 32 if len(pairs) > 16 else 8
        scores = self.model.predict(pairs, batch_size=batch_size)

        scored_candidates = list(zip(candidates, scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        if threshold is not None:
            scored_candidates = [(node, score) for node, score in scored_candidates if score >= threshold]

        return scored_candidates[:top_n]
    

    def _node_to_passage(self, node: Node) -> str:
        """Convert a node to a truncated text representation for reranking.

        Truncates code_snippet and the overall passage to keep cross-encoder
        inference fast, especially on CPU.
        """
        parts = []
        purpose = node.summary.purpose if node.summary and node.summary.purpose else ""
        feature_domain = node.summary.feature_domain if node.summary and node.summary.feature_domain else ""
        code_snippet = (node.code_snippet or "")[:_MAX_CODE_CHARS]
        file_path = node.file_path if node.file_path else ""

        if purpose:
            parts.append(f"Purpose: {purpose}")
        if file_path:
            parts.append(f"File Path: {file_path}") 
        if feature_domain:
            parts.append(f"Feature Domain: {feature_domain}")
        if code_snippet:
            parts.append(f"Code Snippet: {code_snippet}")

        passage = " | ".join(parts)
        return passage[:_MAX_PASSAGE_CHARS]
