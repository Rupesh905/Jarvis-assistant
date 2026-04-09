from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(slots=True)
class AppConfig:
    api_key: str
    model: str
    db_path: Path
    profile_name: str
    recent_messages: int
    memory_limit: int
    default_mode: str

    @classmethod
    def from_env(cls) -> "AppConfig":
        _load_dotenv(Path(".env"))

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY. Add it to your environment before starting Jarvis."
            )

        db_path = Path(os.getenv("JARVIS_DB_PATH", "jarvis_memory.db")).expanduser()

        return cls(
            api_key=api_key,
            model=os.getenv("JARVIS_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            db_path=db_path,
            profile_name=os.getenv("JARVIS_PROFILE_NAME", "Rupesh").strip() or "Rupesh",
            recent_messages=_env_int("JARVIS_RECENT_MESSAGES", 8),
            memory_limit=_env_int("JARVIS_MEMORY_LIMIT", 6),
            default_mode=os.getenv("JARVIS_MODE", "balanced").strip().lower() or "balanced",
        )


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if parsed < 1:
        raise RuntimeError(f"{name} must be at least 1.")
    return parsed


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
