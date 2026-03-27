from abc import ABC, abstractmethod
from typing import Any

class EmbeddingBase(ABC):
    @abstractmethod
    def encode(self, text: str) -> Any:
       pass