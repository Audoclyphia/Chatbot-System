from abc import ABC, abstractmethod
from typing import Iterator

class LLMBase(ABC):
    @abstractmethod
    def call(self, prompt: str) -> str:
        pass

    def call_json(self, prompt: str) -> str:
        """Call the model and request JSON-only output when supported."""
        return self.call(prompt)
    @abstractmethod
    async def stream(self, prompt: str) -> Iterator[str]:
        pass