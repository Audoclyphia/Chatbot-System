from abc import ABC, abstractmethod

class LLMBase(ABC):
    @abstractmethod
    def call(self, prompt: str) -> str:
        pass