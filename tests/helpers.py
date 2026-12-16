"""Shared helpers for the API tests."""

from __future__ import annotations

import io
import json
import wave
from typing import Any

from fastapi.testclient import TestClient
from httpx import Response

SESSION = "test-session-0001"
WEBM = b"\x1a\x45\xdf\xa3" + bytes(64)  # EBML magic followed by filler; the fake STT never decodes it

Event = tuple[str, dict[str, Any]]


def wav_bytes(seconds: float, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(2 * int(seconds * rate)))
    return buffer.getvalue()


def post_audio(
    client: TestClient,
    script: str | None = None,
    *,
    session: str = SESSION,
    data: bytes = WEBM,
    content_type: str = "audio/webm",
    fields: dict[str, str] | None = None,
) -> Response:
    headers = {"X-Fake-Transcript": script} if script else {}
    form = {"session_id": session, **(fields or {})}
    return client.post("/api/turn", data=form, files={"audio": ("turn", data, content_type)}, headers=headers)


def post_text(client: TestClient, text: str, *, session: str = SESSION) -> Response:
    # `files` forces multipart encoding, as the browser's FormData does.
    return client.post("/api/turn", files={"session_id": (None, session), "text": (None, text)})


def events(response: Response) -> list[Event]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    parsed = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        parsed.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def names(stream: list[Event]) -> list[str]:
    return [name for name, _ in stream]


def reply(stream: list[Event]) -> str:
    return "".join(data["delta"] for name, data in stream if name == "text")


def tool_calls(stream: list[Event]) -> list[tuple[str, str]]:
    return [(data["name"], data["result"]["status"]) for name, data in stream if name == "tool_call"]
