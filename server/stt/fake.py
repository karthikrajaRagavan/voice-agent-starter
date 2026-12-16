"""Offline stand-in for speech-to-text. It never looks at the audio."""

from __future__ import annotations

import threading

from .base import AudioClip, SpeechError

SCRIPT: dict[str, str] = {
    "hours": "What are your opening hours on Saturday?",
    "loans": "Which books do I have on loan?",
    "renew": "Please renew The Clockmaker's Garden.",
    "reserve": "I would like to reserve Maps of Small Islands.",
    "yes": "Yes, go ahead.",
    "no": "No, cancel that.",
}
ROTATION: tuple[str, ...] = ("hours", "loans", "reserve", "yes")


class FakeSpeechToText:
    """Returns the scripted utterance named by `hint`, or the next one in ROTATION."""

    def __init__(self) -> None:
        self._next = 0
        self._lock = threading.Lock()

    def transcribe(self, clip: AudioClip, *, hint: str | None = None) -> str:
        if hint is not None:
            if hint not in SCRIPT:
                raise SpeechError(f"Unknown scripted utterance. Use one of: {', '.join(SCRIPT)}.")
            return SCRIPT[hint]
        with self._lock:
            key = ROTATION[self._next % len(ROTATION)]
            self._next += 1
        return SCRIPT[key]
