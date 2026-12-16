"""Speech-to-text providers."""

from __future__ import annotations

from ..config import Settings
from .base import AudioClip, SpeechError, SpeechToText
from .fake import FakeSpeechToText

__all__ = ["AudioClip", "SpeechError", "SpeechToText", "build_stt"]


def build_stt(settings: Settings) -> SpeechToText:
    if settings.stt_provider == "fake":
        return FakeSpeechToText()
    if settings.stt_provider == "google":
        from .google import GoogleSpeechToText  # imported here so offline runs do not need the SDK

        return GoogleSpeechToText(language_code=settings.stt_language)
    raise ValueError(f"Unknown STT_PROVIDER: {settings.stt_provider!r}. Use 'fake' or 'google'.")
