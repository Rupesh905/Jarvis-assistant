from __future__ import annotations

import json
from typing import Any, Iterable

from jarvis.models import Memory, Message
from jarvis.prompts import (
    ASSISTANT_SYSTEM_PROMPT,
    MEMORY_SCHEMA,
    MEMORY_SYSTEM_PROMPT,
    render_conversation_prompt,
    render_memory_prompt,
)


class GeminiBrain:
    def __init__(self, *, api_key: str, model: str) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency `google-genai`. Install it with `pip install -r requirements.txt`."
            ) from exc

        self._genai = genai
        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def stream_reply(
        self,
        *,
        profile_name: str,
        user_message: str,
        retrieved_memories: list[Memory],
        recent_messages: list[Message],
        thinking_budget: int | None,
    ) -> Iterable[str]:
        prompt = render_conversation_prompt(
            profile_name=profile_name,
            user_message=user_message,
            retrieved_memories=retrieved_memories,
            recent_messages=recent_messages,
        )
        config = self._types.GenerateContentConfig(
            system_instruction=ASSISTANT_SYSTEM_PROMPT,
        )
        if thinking_budget is not None:
            config.thinking_config = self._types.ThinkingConfig(thinking_budget=thinking_budget)

        stream = self.client.models.generate_content_stream(
            model=self.model,
            contents=prompt,
            config=config,
        )
        for chunk in stream:
            text = getattr(chunk, "text", None) or ""
            if text:
                yield text

    def extract_memory_writes(
        self,
        *,
        user_message: str,
        assistant_message: str,
        candidate_memories: list[Memory],
    ) -> list[dict[str, Any]]:
        prompt = render_memory_prompt(
            user_message=user_message,
            assistant_message=assistant_message,
            candidate_memories=candidate_memories,
        )

        config = self._types.GenerateContentConfig(
            system_instruction=MEMORY_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=MEMORY_SCHEMA,
            thinking_config=self._types.ThinkingConfig(thinking_budget=0),
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        raw_text = getattr(response, "text", "") or "{}"
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            return []

        writes = payload.get("writes", [])
        if not isinstance(writes, list):
            return []
        return [write for write in writes if isinstance(write, dict)]
