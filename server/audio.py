"""Checks on an uploaded audio clip before it reaches speech-to-text."""

from __future__ import annotations

import io
import wave
from typing import Literal

from .config import Settings
from .stt.base import AudioClip

_KINDS: dict[str, Literal["webm", "wav"]] = {"audio/webm": "webm", "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav"}
_WEBM_MAGIC = b"\x1a\x45\xdf\xa3"  # EBML header


class UploadRejected(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _wav_seconds(data: bytes) -> float:
    try:
        with wave.open(io.BytesIO(data)) as wav:
            return float(wav.getnframes() / wav.getframerate())
    except (wave.Error, EOFError, ZeroDivisionError) as error:
        raise UploadRejected(415, "The WAV file could not be read. Send uncompressed PCM WAV.") from error


def check_clip(data: bytes, content_type: str | None, declared_seconds: float | None, settings: Settings) -> AudioClip:
    """Validate type, size and duration. Raises UploadRejected with an HTTP status.

    WAV duration is measured from the file. WebM from MediaRecorder carries no
    duration in its header, so for WebM only the duration the client declared
    is checked and the byte limit is the hard bound.
    """
    kind = _KINDS.get((content_type or "").split(";")[0].strip().lower())
    if kind is None:
        raise UploadRejected(415, "Unsupported audio type. Send audio/webm (Opus) or audio/wav.")
    if not data:
        raise UploadRejected(400, "The audio upload is empty.")
    if len(data) > settings.max_upload_bytes:
        raise UploadRejected(413, f"The recording is larger than the limit of {settings.max_upload_bytes} bytes.")
    looks_right = data.startswith(_WEBM_MAGIC) if kind == "webm" else data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if not looks_right:
        raise UploadRejected(415, "The upload does not match its declared audio type.")
    seconds = _wav_seconds(data) if kind == "wav" else declared_seconds
    if seconds is not None and seconds > settings.max_audio_seconds:
        raise UploadRejected(413, f"The recording is longer than the limit of {settings.max_audio_seconds} seconds.")
    return AudioClip(data=data, kind=kind)
