from __future__ import annotations

from pathlib import Path
import json
import re
import sqlite3
from typing import Iterable

from jarvis.models import Memory, Message


TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


class JarvisDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                summary TEXT NOT NULL,
                detail TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                importance INTEGER NOT NULL DEFAULT 3,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_used_at TEXT
            );

            CREATE TABLE IF NOT EXISTS memory_links (
                source_memory_id INTEGER NOT NULL,
                target_memory_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source_memory_id, target_memory_id, relation),
                FOREIGN KEY (source_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (target_memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );
            """
        )
        self.conn.commit()

    def next_turn_index(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(turn_index), 0) AS max_turn FROM messages").fetchone()
        return int(row["max_turn"]) + 1

    def add_message(self, role: str, content: str, turn_index: int) -> int:
        cursor = self.conn.execute(
            """
            INSERT INTO messages(role, content, turn_index)
            VALUES (?, ?, ?)
            """,
            (role, content, turn_index),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def recent_messages(self, limit: int) -> list[Message]:
        rows = self.conn.execute(
            """
            SELECT id, role, content, turn_index, created_at
            FROM messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_message(row) for row in reversed(rows)]

    def upsert_memory(
        self,
        *,
        memory_id: int | None,
        category: str,
        summary: str,
        detail: str,
        tags: list[str],
        importance: int,
    ) -> int:
        tags_json = json.dumps(sorted({tag.strip().lower() for tag in tags if tag.strip()}))
        if memory_id is None:
            cursor = self.conn.execute(
                """
                INSERT INTO memories(category, summary, detail, tags_json, importance)
                VALUES (?, ?, ?, ?, ?)
                """,
                (category, summary.strip(), detail.strip(), tags_json, importance),
            )
            self.conn.commit()
            return int(cursor.lastrowid)

        self.conn.execute(
            """
            UPDATE memories
            SET category = ?,
                summary = ?,
                detail = ?,
                tags_json = ?,
                importance = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (category, summary.strip(), detail.strip(), tags_json, importance, memory_id),
        )
        self.conn.commit()
        return memory_id

    def get_memory(self, memory_id: int) -> Memory | None:
        row = self.conn.execute(
            """
            SELECT id, category, summary, detail, tags_json, importance, created_at, updated_at, last_used_at
            FROM memories
            WHERE id = ?
            """,
            (memory_id,),
        ).fetchone()
        return None if row is None else self._row_to_memory(row)

    def list_memories(self, limit: int = 50) -> list[Memory]:
        rows = self.conn.execute(
            """
            SELECT id, category, summary, detail, tags_json, importance, created_at, updated_at, last_used_at
            FROM memories
            ORDER BY updated_at DESC, importance DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def search_memories(self, query: str, limit: int = 6) -> list[Memory]:
        tokens = set(TOKEN_RE.findall(query.lower()))
        if not tokens:
            return []

        scored: list[Memory] = []
        for memory in self.list_memories(limit=500):
            haystack = " ".join([memory.summary, memory.detail, " ".join(memory.tags)]).lower()
            memory_tokens = set(TOKEN_RE.findall(haystack))
            overlap = tokens & memory_tokens
            if not overlap:
                continue
            bonus = 0.15 * memory.importance
            memory.score = len(overlap) + bonus
            scored.append(memory)

        scored.sort(key=lambda item: (item.score, item.importance, item.updated_at, item.id), reverse=True)
        selected = scored[:limit]
        for memory in selected:
            self.touch_memory(memory.id)
        return selected

    def touch_memory(self, memory_id: int) -> None:
        self.conn.execute(
            """
            UPDATE memories
            SET last_used_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (memory_id,),
        )
        self.conn.commit()

    def replace_links(self, memory_id: int, related: Iterable[tuple[int, str, float]]) -> None:
        self.conn.execute(
            """
            DELETE FROM memory_links
            WHERE source_memory_id = ? OR target_memory_id = ?
            """,
            (memory_id, memory_id),
        )

        for other_id, relation, score in related:
            if other_id == memory_id:
                continue
            source_id, target_id = sorted((memory_id, other_id))
            self.conn.execute(
                """
                INSERT OR REPLACE INTO memory_links(source_memory_id, target_memory_id, relation, score)
                VALUES (?, ?, ?, ?)
                """,
                (source_id, target_id, relation, score),
            )
        self.conn.commit()

    def neighbors(self, memory_id: int, limit: int = 6) -> list[tuple[Memory, str, float]]:
        rows = self.conn.execute(
            """
            SELECT
                CASE
                    WHEN source_memory_id = ? THEN target_memory_id
                    ELSE source_memory_id
                END AS other_id,
                relation,
                score
            FROM memory_links
            WHERE source_memory_id = ? OR target_memory_id = ?
            ORDER BY score DESC, other_id DESC
            LIMIT ?
            """,
            (memory_id, memory_id, memory_id, limit),
        ).fetchall()

        results: list[tuple[Memory, str, float]] = []
        for row in rows:
            memory = self.get_memory(int(row["other_id"]))
            if memory is not None:
                results.append((memory, str(row["relation"]), float(row["score"])))
        return results

    def delete_memory(self, memory_id: int) -> bool:
        cursor = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()
        return cursor.rowcount > 0

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        return Message(
            id=int(row["id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            turn_index=int(row["turn_index"]),
            created_at=str(row["created_at"]),
        )

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        tags = json.loads(str(row["tags_json"]))
        return Memory(
            id=int(row["id"]),
            category=str(row["category"]),
            summary=str(row["summary"]),
            detail=str(row["detail"]),
            tags=[str(tag) for tag in tags],
            importance=int(row["importance"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_used_at=None if row["last_used_at"] is None else str(row["last_used_at"]),
        )
