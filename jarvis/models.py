from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Message:
    id: int
    role: str
    content: str
    turn_index: int
    created_at: str


@dataclass(slots=True)
class Memory:
    id: int
    category: str
    summary: str
    detail: str
    tags: list[str] = field(default_factory=list)
    importance: int = 3
    created_at: str = ""
    updated_at: str = ""
    last_used_at: str | None = None
    score: float = 0.0
