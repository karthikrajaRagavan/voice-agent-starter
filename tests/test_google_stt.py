"""Request and response mapping of the Google speech-to-text provider, with a stubbed client.

These tests build real SDK request and response types but make no network call.
They do not show that the live service accepts the request.
"""

from __future__ import annotations

import pytest
from google.cloud import speech

from server.stt.base import AudioClip, SpeechError
from server.stt.google import GoogleSpeechToText


class StubSpeechClient:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = transcripts
        self.config: speech.RecognitionConfig | None = None
        self.audio: speech.RecognitionAudio | None = None
        self.timeout: float | None = None

    def recognize(
        self, *, config: speech.RecognitionConfig, audio: speech.RecognitionAudio, timeout: float
    ) -> speech.RecognizeResponse:
        self.config, self.audio, self.timeout = config, audio, timeout
        return speech.RecognizeResponse(
            results=[
                speech.SpeechRecognitionResult(alternatives=[speech.SpeechRecognitionAlternative(transcript=text)])
                for text in self._transcripts
            ]
        )


def test_webm_clip_is_sent_as_webm_opus_at_48_khz() -> None:
    stub = StubSpeechClient(["What are your opening hours?"])
    provider = GoogleSpeechToText(language_code="en-GB", client=stub)

    transcript = provider.transcribe(AudioClip(b"webm-bytes", "webm"))

    assert transcript == "What are your opening hours?"
    assert stub.config.encoding == speech.RecognitionConfig.AudioEncoding.WEBM_OPUS
    assert stub.config.sample_rate_hertz == 48_000
    assert stub.config.language_code == "en-GB"
    assert stub.audio.content == b"webm-bytes"
    assert stub.timeout > 0


def test_wav_clip_leaves_encoding_and_sample_rate_to_the_file_header() -> None:
    stub = StubSpeechClient(["Hello."])
    GoogleSpeechToText(language_code="en-US", client=stub).transcribe(AudioClip(b"wav-bytes", "wav"))

    assert stub.config.encoding == speech.RecognitionConfig.AudioEncoding.ENCODING_UNSPECIFIED
    assert stub.config.sample_rate_hertz == 0
    assert stub.audio.content == b"wav-bytes"


def test_results_are_joined_into_one_transcript() -> None:
    stub = StubSpeechClient([" I would like to reserve ", "Maps of Small Islands. "])
    provider = GoogleSpeechToText(language_code="en-US", client=stub)
    assert provider.transcribe(AudioClip(b"x", "webm")) == "I would like to reserve Maps of Small Islands."


def test_the_fake_transcript_header_is_ignored() -> None:
    stub = StubSpeechClient(["Real words."])
    provider = GoogleSpeechToText(language_code="en-US", client=stub)
    assert provider.transcribe(AudioClip(b"x", "webm"), hint="hours") == "Real words."


@pytest.mark.parametrize("transcripts", [[], [""], ["  "]])
def test_no_recognised_speech_raises_a_speech_error(transcripts: list[str]) -> None:
    provider = GoogleSpeechToText(language_code="en-US", client=StubSpeechClient(transcripts))
    with pytest.raises(SpeechError):
        provider.transcribe(AudioClip(b"x", "webm"))
