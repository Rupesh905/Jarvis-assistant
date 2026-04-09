from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.db import JarvisDB
from jarvis.memory import MemoryManager
from jarvis.models import Memory


class FakeWriter:
    def __init__(self, writes: list[dict[str, object]]) -> None:
        self.writes = writes

    def extract_memory_writes(
        self,
        *,
        user_message: str,
        assistant_message: str,
        candidate_memories: list[Memory],
    ) -> list[dict[str, object]]:
        return self.writes


class MemoryStoreTests(unittest.TestCase):
    def test_search_and_graph_links(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = JarvisDB(Path(temp_dir) / "memory.db")
            manager = MemoryManager(
                db,
                FakeWriter(
                    [
                        {
                            "action": "create",
                            "target_memory_id": None,
                            "category": "project",
                            "summary": "User is building Jarvis",
                            "detail": "Jarvis is a private AI assistant with memory.",
                            "importance": 5,
                            "tags": ["jarvis", "assistant", "memory"],
                            "reason": "Stable project context",
                        },
                        {
                            "action": "create",
                            "target_memory_id": None,
                            "category": "preference",
                            "summary": "User wants privacy-first design",
                            "detail": "The assistant should keep long-term memory local when possible.",
                            "importance": 5,
                            "tags": ["privacy", "memory", "local"],
                            "reason": "Stable preference",
                        },
                    ]
                ),
            )

            saved = manager.absorb_turn(
                "I want to build Jarvis with private memory.",
                "We can do that with local storage and selective retrieval.",
            )
            self.assertEqual(len(saved), 2)

            found = db.search_memories("jarvis private memory", limit=5)
            self.assertGreaterEqual(len(found), 2)
            self.assertEqual(found[0].category, "project")

            neighbors = db.neighbors(saved[0].id, limit=5)
            self.assertTrue(neighbors)
            db.close()


if __name__ == "__main__":
    unittest.main()
