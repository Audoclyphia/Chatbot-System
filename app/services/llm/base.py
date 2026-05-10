from abc import ABC, abstractmethod
from typing import Iterator

class LLMBase(ABC):
    @abstractmethod
    def call(self, prompt: str) -> str:
        pass
    @abstractmethod
    async def stream(self, prompt: str) -> Iterator[str]:
        pass