from abc import ABC, abstractmethod
from typing import Any

class RerankerBase(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list) -> Any:
        """Rerank a list of candidate results based on their relevance to the query."""
        pass