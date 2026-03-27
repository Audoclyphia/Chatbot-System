from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime


@dataclass
class Repository:
    name: str
    owner: str
    full_name: str
    clone_url: str
    html_url: str
    default_branch: str
    description: Optional[str] = None
    language: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    is_private: bool = False
    size: int = 0
    forks_count: int = 0
    stargazers_count: int = 0
    watchers_count: int = 0
    open_issues_count: int = 0
    
    @property
    def identifier(self) -> str:
        return self.full_name