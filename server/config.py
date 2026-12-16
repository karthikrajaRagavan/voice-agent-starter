"""Settings read from environment variables. API keys are not stored here."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    stt_provider: str = "fake"
    agent_provider: str = "rule"
    stt_language: str = "en-US"
    gemini_model: str = "gemini-3.1-flash-lite"
    max_upload_bytes: int = 1_000_000
    max_audio_seconds: int = 30
    max_text_chars: int = 500
    max_history_turns: int = 10
    max_sessions: int = 200

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            stt_provider=os.environ.get("STT_PROVIDER", defaults.stt_provider),
            agent_provider=os.environ.get("AGENT_PROVIDER", defaults.agent_provider),
            stt_language=os.environ.get("STT_LANGUAGE", defaults.stt_language),
            gemini_model=os.environ.get("GEMINI_MODEL", defaults.gemini_model),
            max_upload_bytes=int(os.environ.get("MAX_UPLOAD_BYTES", defaults.max_upload_bytes)),
            max_audio_seconds=int(os.environ.get("MAX_AUDIO_SECONDS", defaults.max_audio_seconds)),
            max_text_chars=int(os.environ.get("MAX_TEXT_CHARS", defaults.max_text_chars)),
            max_history_turns=int(os.environ.get("MAX_HISTORY_TURNS", defaults.max_history_turns)),
            max_sessions=int(os.environ.get("MAX_SESSIONS", defaults.max_sessions)),
        )
