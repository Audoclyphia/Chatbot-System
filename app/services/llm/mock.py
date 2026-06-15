import asyncio
from typing import AsyncIterator
from app.services.llm.base import LLMBase

class MockLLM(LLMBase):
    def call(self, prompt: str) -> str:
        return "This is a mocked LLM response."

    def call_json(self, prompt: str) -> str:
        # Mocking the JSON response expected by `ChatService._generate_title`
        return '{"title": "Mock Title"}'

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        words = ["This", " is", " a", " simulated", " streamed", " LLM", " response", " for", " load", " testing."]
        for word in words:
            await asyncio.sleep(0.05)  # Simulate some latency
            yield word
