"""Upload limits and input validation on POST /api/turn."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server.app import FORM_OVERHEAD_BYTES, create_app
from server.config import Settings

from .helpers import SESSION, WEBM, events, names, post_audio, post_text, wav_bytes


def small_limits() -> TestClient:
    return TestClient(create_app(Settings(max_upload_bytes=1000, max_audio_seconds=1, max_text_chars=20)))


def test_unsupported_content_type_is_rejected(client: TestClient) -> None:
    for content_type in ("text/plain", "audio/mpeg", "application/octet-stream"):
        assert post_audio(client, content_type=content_type).status_code == 415


def test_content_that_does_not_match_its_declared_type_is_rejected(client: TestClient) -> None:
    assert post_audio(client, data=b"<html>not audio</html>").status_code == 415
    assert post_audio(client, data=WEBM, content_type="audio/wav").status_code == 415
    assert post_audio(client, data=b"RIFF\x00\x00\x00\x00WAVEjunk", content_type="audio/wav").status_code == 415


def test_codec_parameter_on_the_content_type_is_accepted(client: TestClient) -> None:
    assert names(events(post_audio(client, "hours", content_type="audio/webm;codecs=opus")))[-1] == "done"


def test_upload_over_the_byte_limit_is_rejected() -> None:
    client = small_limits()
    assert post_audio(client, data=WEBM + bytes(1000)).status_code == 413  # caught after reading the file part
    assert post_audio(client, data=WEBM + bytes(FORM_OVERHEAD_BYTES + 1000)).status_code == 413  # caught from Content-Length


def test_upload_without_content_length_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/turn",
        content=iter([b"--x\r\n", b"--x--\r\n"]),  # a streamed body is sent chunked, with no Content-Length
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 411


def test_recording_over_the_duration_limit_is_rejected() -> None:
    client = small_limits()  # limit: 1 second
    # WebM: the duration declared by the client is checked.
    assert post_audio(client, fields={"duration_ms": "1500"}).status_code == 413
    # WAV: the duration is measured from the file, whatever the client declares.
    long_wav = wav_bytes(seconds=1.5, rate=200)
    assert len(long_wav) < 1000, "must be under the byte limit so that only the duration is over"
    assert post_audio(client, data=long_wav, content_type="audio/wav", fields={"duration_ms": "100"}).status_code == 413
    assert post_audio(client, data=wav_bytes(seconds=0.5, rate=200), content_type="audio/wav").status_code == 200


def test_short_wav_and_webm_within_limits_are_accepted(client: TestClient) -> None:
    assert names(events(post_audio(client, "loans", data=wav_bytes(0.5), content_type="audio/wav")))[-1] == "done"
    assert names(events(post_audio(client, "loans", fields={"duration_ms": "2500"})))[-1] == "done"


def test_malformed_duration_is_rejected(client: TestClient) -> None:
    assert post_audio(client, fields={"duration_ms": "-5"}).status_code == 400
    assert post_audio(client, fields={"duration_ms": "soon"}).status_code == 400


def test_empty_audio_is_rejected(client: TestClient) -> None:
    assert post_audio(client, data=b"").status_code == 400


def test_exactly_one_of_audio_or_text_is_required(client: TestClient) -> None:
    assert post_audio(client, fields={"text": "hello"}).status_code == 400
    assert client.post("/api/turn", files={"session_id": (None, SESSION)}).status_code == 400
    assert post_text(client, "   ").status_code == 400


def test_text_over_the_length_limit_is_rejected() -> None:
    assert post_text(small_limits(), "x" * 21).status_code == 413


def test_bad_session_ids_are_rejected(client: TestClient) -> None:
    for session in ("short", "has spaces in it", "x" * 65, "../../etc/passwd"):
        assert post_text(client, "hello", session=session).status_code == 400
    assert client.post("/api/turn", files={"text": (None, "hello")}).status_code == 400
