"""Speech-to-text interface: one audio clip in, one transcript out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class AudioClip:
    data: bytes
    kind: Literal["webm", "wav"]


class SpeechError(Exception):
    """Transcription failed in a way the user can act on. The message is shown to the user."""


class SpeechToText(Protocol):
    def transcribe(self, clip: AudioClip, *, hint: str | None = None) -> str:
        """Return the transcript of one spoken turn.

        `hint` is the value of the X-Fake-Transcript request header. Only the
        fake provider reads it; real providers ignore it.
        """
        ...
