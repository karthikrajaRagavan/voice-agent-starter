"""Speech-to-text with the google-cloud-speech synchronous recognize call.

Written against google-cloud-speech 2.41.0 (the v1 API). Not run live.
Authentication uses Application Default Credentials; no key is read here.
"""

from __future__ import annotations

from google.cloud import speech

from .base import AudioClip, SpeechError

# Chrome's MediaRecorder writes Opus at 48 kHz. For WAV the service reads the
# encoding and sample rate from the file header, so neither is set.
WEBM_OPUS_SAMPLE_RATE_HERTZ = 48_000
REQUEST_TIMEOUT_SECONDS = 30.0


class GoogleSpeechToText:
    def __init__(self, language_code: str, client: speech.SpeechClient | None = None) -> None:
        self._language_code = language_code
        self._client = client or speech.SpeechClient()

    def transcribe(self, clip: AudioClip, *, hint: str | None = None) -> str:
        audio_format = (
            {"encoding": speech.RecognitionConfig.AudioEncoding.WEBM_OPUS, "sample_rate_hertz": WEBM_OPUS_SAMPLE_RATE_HERTZ}
            if clip.kind == "webm"
            else {}
        )
        response = self._client.recognize(
            config=speech.RecognitionConfig(
                language_code=self._language_code, enable_automatic_punctuation=True, **audio_format
            ),
            audio=speech.RecognitionAudio(content=clip.data),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        pieces = [result.alternatives[0].transcript.strip() for result in response.results if result.alternatives]
        transcript = " ".join(piece for piece in pieces if piece)
        if not transcript:
            raise SpeechError("I did not catch that. Please try again.")
        return transcript
