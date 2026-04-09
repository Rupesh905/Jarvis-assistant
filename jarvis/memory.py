from __future__ import annotations

import re
from typing import Protocol

from jarvis.db import JarvisDB
from jarvis.models import Memory


TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


class MemoryWriter(Protocol):
    def extract_memory_writes(
        self,
        *,
        user_message: str,
        assistant_message: str,
        candidate_memories: list[Memory],
    ) -> list[dict[str, object]]:
        ...


class MemoryManager:
    def __init__(self, db: JarvisDB, writer: MemoryWriter, *, retrieval_limit: int = 6) -> None:
        self.db = db
        self.writer = writer
        self.retrieval_limit = retrieval_limit

    def retrieve(self, query: str) -> list[Memory]:
        return self.db.search_memories(query, limit=self.retrieval_limit)

    def absorb_turn(self, user_message: str, assistant_message: str) -> list[Memory]:
        candidates = self.db.search_memories(user_message, limit=4)
        writes = self.writer.extract_memory_writes(
            user_message=user_message,
            assistant_message=assistant_message,
            candidate_memories=candidates,
        )

        saved: list[Memory] = []
        for write in writes[:3]:
            action = str(write.get("action", "ignore")).lower()
            if action == "ignore":
                continue

            target_id = write.get("target_memory_id")
            if not isinstance(target_id, int):
                target_id = None
            if target_id is not None and self.db.get_memory(target_id) is None:
                target_id = None

            category = str(write.get("category", "fact")).strip().lower() or "fact"
            summary = str(write.get("summary", "")).strip()
            detail = str(write.get("detail", "")).strip()
            importance = _clamp_importance(write.get("importance"))
            tags = _normalize_tags(write.get("tags"))

            if not summary or not detail:
                continue

            if action == "update" and target_id is None:
                action = "create"

            memory_id = self.db.upsert_memory(
                memory_id=target_id if action == "update" else None,
                category=category,
                summary=summary,
                detail=detail,
                tags=tags,
                importance=importance,
            )
            memory = self.db.get_memory(memory_id)
            if memory is None:
                continue
            saved.append(memory)
            self._refresh_links(memory)
        return saved

    def _refresh_links(self, memory: Memory) -> None:
        related: list[tuple[int, str, float]] = []
        memory_tokens = _memory_tokens(memory)
        if not memory_tokens:
            self.db.replace_links(memory.id, [])
            return

        for candidate in self.db.list_memories(limit=250):
            if candidate.id == memory.id:
                continue
            overlap = memory_tokens & _memory_tokens(candidate)
            if len(overlap) < 2:
                continue
            score = float(len(overlap) + min(memory.importance, candidate.importance) * 0.1)
            related.append((candidate.id, "related", score))

        related.sort(key=lambda item: item[2], reverse=True)
        self.db.replace_links(memory.id, related[:6])


def _normalize_tags(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    tags: list[str] = []
    for item in value:
        tag = str(item).strip().lower()
        if tag:
            tags.append(tag)
    return tags[:6]


def _clamp_importance(value: object) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 3
    return max(1, min(5, parsed))


def _memory_tokens(memory: Memory) -> set[str]:
    text = " ".join([memory.summary, memory.detail, " ".join(memory.tags)]).lower()
    return set(TOKEN_RE.findall(text))
