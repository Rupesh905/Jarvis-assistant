from __future__ import annotations

from textwrap import shorten

from jarvis.brain import GeminiBrain
from jarvis.config import AppConfig
from jarvis.db import JarvisDB
from jarvis.memory import MemoryManager


MODE_BUDGETS: dict[str, int | None] = {
    "fast": 0,
    "balanced": 256,
    "deep": 1024,
}


class JarvisApp:
    def __init__(self) -> None:
        self.config = AppConfig.from_env()
        self.db = JarvisDB(self.config.db_path)
        self.brain = GeminiBrain(api_key=self.config.api_key, model=self.config.model)
        self.memory = MemoryManager(self.db, self.brain, retrieval_limit=self.config.memory_limit)
        self.turn_index = self.db.next_turn_index()
        self.mode = self.config.default_mode if self.config.default_mode in MODE_BUDGETS else "balanced"

    def run(self) -> None:
        print("Jarvis is online.")
        print(f"Model: {self.config.model}")
        print("Type /help for commands.\n")

        try:
            while True:
                raw = input("You: ").strip()
                if not raw:
                    continue
                if raw.startswith("/"):
                    if self._handle_command(raw):
                        return
                    continue
                self._handle_message(raw)
        finally:
            self.db.close()

    def _handle_message(self, user_message: str) -> None:
        recent_messages = self.db.recent_messages(self.config.recent_messages)
        retrieved_memories = self.memory.retrieve(user_message)
        self.db.add_message("user", user_message, self.turn_index)

        print("Jarvis: ", end="", flush=True)
        chunks: list[str] = []
        try:
            for chunk in self.brain.stream_reply(
                profile_name=self.config.profile_name,
                user_message=user_message,
                retrieved_memories=retrieved_memories,
                recent_messages=recent_messages,
                thinking_budget=MODE_BUDGETS[self.mode],
            ):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
        except Exception as exc:
            print(f"\n[error] {exc}")
            return

        assistant_message = "".join(chunks).strip()
        print("\n")
        if not assistant_message:
            print("[warning] Gemini returned an empty reply.\n")
            return

        self.db.add_message("assistant", assistant_message, self.turn_index)

        try:
            saved = self.memory.absorb_turn(user_message, assistant_message)
        except Exception as exc:
            print(f"[memory warning] Could not update memory: {exc}\n")
            self.turn_index += 1
            return

        if saved:
            print(f"[memory] Saved {len(saved)} item(s).\n")
        self.turn_index += 1

    def _handle_command(self, raw: str) -> bool:
        parts = raw.split()
        command = parts[0].lower()

        if command in {"/exit", "/quit"}:
            print("Shutting down Jarvis.")
            return True

        if command == "/help":
            print(
                "\nCommands:\n"
                "  /help                Show this help\n"
                "  /mode fast|balanced|deep\n"
                "                       Change Gemini thinking budget\n"
                "  /memories            List saved memories\n"
                "  /show <id>           Show one memory in full\n"
                "  /graph <id>          Show related memories\n"
                "  /forget <id>         Delete one memory\n"
                "  /exit                Quit Jarvis\n"
            )
            return False

        if command == "/mode":
            if len(parts) != 2 or parts[1].lower() not in MODE_BUDGETS:
                print("Usage: /mode fast|balanced|deep\n")
                return False
            self.mode = parts[1].lower()
            print(f"Thinking mode set to {self.mode}.\n")
            return False

        if command == "/memories":
            memories = self.db.list_memories(limit=12)
            if not memories:
                print("No saved memories yet.\n")
                return False
            print()
            for memory in memories:
                summary = shorten(memory.summary, width=72, placeholder="...")
                print(f"#{memory.id:<3} [{memory.category:<12}] {summary}")
            print()
            return False

        if command == "/show":
            memory_id = _parse_memory_id(parts)
            if memory_id is None:
                print("Usage: /show <id>\n")
                return False
            memory = self.db.get_memory(memory_id)
            if memory is None:
                print("Memory not found.\n")
                return False
            print(
                "\n"
                f"#{memory.id} [{memory.category}] importance={memory.importance}\n"
                f"Summary: {memory.summary}\n"
                f"Detail: {memory.detail}\n"
                f"Tags: {', '.join(memory.tags) if memory.tags else 'none'}\n"
            )
            return False

        if command == "/graph":
            memory_id = _parse_memory_id(parts)
            if memory_id is None:
                print("Usage: /graph <id>\n")
                return False
            center = self.db.get_memory(memory_id)
            if center is None:
                print("Memory not found.\n")
                return False
            neighbors = self.db.neighbors(memory_id, limit=8)
            print(f"\nGraph around #{center.id}: {center.summary}")
            if not neighbors:
                print("- No related memories yet.\n")
                return False
            for memory, relation, score in neighbors:
                print(f"- {relation:<8} #{memory.id:<3} score={score:.2f} {memory.summary}")
            print()
            return False

        if command == "/forget":
            memory_id = _parse_memory_id(parts)
            if memory_id is None:
                print("Usage: /forget <id>\n")
                return False
            if self.db.delete_memory(memory_id):
                print(f"Deleted memory #{memory_id}.\n")
            else:
                print("Memory not found.\n")
            return False

        print("Unknown command. Type /help.\n")
        return False


def _parse_memory_id(parts: list[str]) -> int | None:
    if len(parts) != 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None
