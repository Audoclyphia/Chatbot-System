from abc import ABC, abstractmethod
from typing import Any, Dict

class RelationalDBBase(ABC):
    @abstractmethod
    def execute_query(self, query: str, params: Dict[str, Any] = None):
        pass

    @abstractmethod
    def get_session(self, session_id: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_history_messages(self, session_id: str, limit: int | None = None) -> Dict[str, Any]:
        pass

    @abstractmethod
    def save_message(self, session_id: str, role: str, content: str):
        pass

    @abstractmethod
    def save_session(self, session_id: str):
        pass