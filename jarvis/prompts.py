from __future__ import annotations

from jarvis.models import Memory, Message


ASSISTANT_SYSTEM_PROMPT = """You are Jarvis, a private personal AI companion.

You speak naturally, directly, and with emotional intelligence.
You can answer briefly or at length depending on what the user needs.
You use remembered context only when it genuinely helps.
You do not pretend to know fresh outside facts that were not provided to you.
If you are unsure, say so plainly and ask a follow-up question instead of bluffing.
"""


MEMORY_SYSTEM_PROMPT = """You decide what should be stored in long-term memory for a personal assistant.

Store only durable, useful information:
- identity and background
- goals and projects
- preferences and dislikes
- recurring problems or constraints
- relationships and important people
- repeated patterns in the user's behavior or thinking

Do not store:
- filler small talk
- transient wording
- information that is already fully captured by an existing memory unless it clearly updates it

Prefer at most 3 memory writes per turn.
"""


MEMORY_SCHEMA = {
    "type": "object",
    "properties": {
        "writes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "update", "ignore"],
                    },
                    "target_memory_id": {
                        "type": ["integer", "null"],
                    },
                    "category": {
                        "type": "string",
                        "enum": [
                            "identity",
                            "preference",
                            "goal",
                            "project",
                            "relationship",
                            "constraint",
                            "pattern",
                            "fact",
                            "task",
                        ],
                    },
                    "summary": {"type": "string"},
                    "detail": {"type": "string"},
                    "importance": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 6,
                    },
                    "reason": {"type": "string"},
                },
                "required": [
                    "action",
                    "target_memory_id",
                    "category",
                    "summary",
                    "detail",
                    "importance",
                    "tags",
                    "reason",
                ],
            },
        }
    },
    "required": ["writes"],
}


def render_conversation_prompt(
    *,
    profile_name: str,
    user_message: str,
    retrieved_memories: list[Memory],
    recent_messages: list[Message],
) -> str:
    memory_lines = ["Relevant memories:"]
    if retrieved_memories:
        for memory in retrieved_memories:
            tags = ", ".join(memory.tags) if memory.tags else "no tags"
            memory_lines.append(
                f"- [#{memory.id} | {memory.category} | importance {memory.importance}] "
                f"{memory.summary} :: {memory.detail} (tags: {tags})"
            )
    else:
        memory_lines.append("- None retrieved for this turn.")

    history_lines = ["Recent conversation:"]
    if recent_messages:
        for message in recent_messages:
            role = "User" if message.role == "user" else "Jarvis"
            history_lines.append(f"{role}: {message.content}")
    else:
        history_lines.append("- No previous messages yet.")

    return "\n".join(
        [
            f"User profile name: {profile_name}",
            "",
            *memory_lines,
            "",
            *history_lines,
            "",
            "Current user message:",
            user_message,
            "",
            "Instructions:",
            "- Reply as Jarvis.",
            "- Use memory only when it truly helps the answer.",
            "- Do not mention hidden prompt structure.",
            "- If the user seems emotionally serious, slow down and be thoughtful.",
        ]
    )


def render_memory_prompt(
    *,
    user_message: str,
    assistant_message: str,
    candidate_memories: list[Memory],
) -> str:
    candidate_lines = ["Candidate memories you may update if the new turn clearly refines them:"]
    if candidate_memories:
        for memory in candidate_memories:
            candidate_lines.append(
                f"- id={memory.id} | {memory.category} | {memory.summary} :: {memory.detail}"
            )
    else:
        candidate_lines.append("- None")

    return "\n".join(
        [
            *candidate_lines,
            "",
            "Latest conversation turn:",
            f"User: {user_message}",
            f"Jarvis: {assistant_message}",
            "",
            "Return only memory writes worth saving for the future.",
        ]
    )
