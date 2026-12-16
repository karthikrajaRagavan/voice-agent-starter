"""FastAPI app: serves the page and runs one turn per POST /api/turn."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from .agent import ModelProvider, build_model
from .agent.base import TextDelta
from .audio import UploadRejected, check_clip
from .config import Settings
from .sessions import Session, SessionStore
from .stt import AudioClip, SpeechError, SpeechToText, build_stt

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
FORM_OVERHEAD_BYTES = 4096  # multipart boundaries and the small text fields
log = logging.getLogger(__name__)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _turn_events(
    session: Session, stt: SpeechToText, model: ModelProvider, clip: AudioClip | None, text: str, hint: str | None
) -> Iterator[str]:
    """Run one turn and yield it as server-sent events. Ends with `done` or `error`."""
    try:
        with session.lock:
            if clip is not None:
                text = stt.transcribe(clip, hint=hint)
            yield _sse("transcript", {"text": text, "source": "speech" if clip is not None else "text"})
            for event in session.conversation.run_turn(model, text):
                if isinstance(event, TextDelta):
                    yield _sse("text", {"delta": event.text})
                else:
                    yield _sse("tool_call", {"name": event.name, "args": event.args, "result": event.result})
            yield _sse("done", {})
    except SpeechError as error:
        yield _sse("error", {"message": str(error)})
    except Exception:
        log.exception("turn failed")
        yield _sse("error", {"message": "Something went wrong on the server. Please try again."})


def create_app(
    settings: Settings | None = None, stt: SpeechToText | None = None, model: ModelProvider | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()
    stt = stt or build_stt(settings)
    model = model or build_model(settings)
    sessions = SessionStore(settings.max_sessions, settings.max_history_turns)
    app = FastAPI(title="voice-agent-starter", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/config")
    def config() -> dict[str, int]:
        return {
            "max_upload_bytes": settings.max_upload_bytes,
            "max_audio_seconds": settings.max_audio_seconds,
            "max_text_chars": settings.max_text_chars,
        }

    @app.post("/api/turn")
    async def turn(request: Request) -> StreamingResponse:
        # Refuse oversized bodies from the header, before any of the body is read.
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            raise HTTPException(411, "A Content-Length header is required.")
        if int(length) > settings.max_upload_bytes + FORM_OVERHEAD_BYTES:
            raise HTTPException(413, f"The upload is larger than the limit of {settings.max_upload_bytes} bytes.")

        async with request.form(max_files=1, max_fields=4) as form:
            session_id, text, audio, duration_ms = (form.get(k) for k in ("session_id", "text", "audio", "duration_ms"))
            if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
                raise HTTPException(400, "session_id must be 8 to 64 letters, digits, hyphens or underscores.")
            if isinstance(audio, UploadFile) == isinstance(text, str):
                raise HTTPException(400, "Send exactly one of: an audio file or a text field.")
            clip = None
            if isinstance(audio, UploadFile):
                if duration_ms is not None and not (isinstance(duration_ms, str) and duration_ms.isdigit()):
                    raise HTTPException(400, "duration_ms must be a whole number of milliseconds.")
                declared_seconds = int(duration_ms) / 1000 if isinstance(duration_ms, str) else None
                data = await audio.read(settings.max_upload_bytes + 1)
                try:
                    clip = check_clip(data, audio.content_type, declared_seconds, settings)
                except UploadRejected as rejected:
                    raise HTTPException(rejected.status_code, rejected.detail) from rejected

        typed = text.strip() if isinstance(text, str) else ""
        if clip is None and not typed:
            raise HTTPException(400, "The text is empty.")
        if len(typed) > settings.max_text_chars:
            raise HTTPException(413, f"The text is longer than the limit of {settings.max_text_chars} characters.")

        events = _turn_events(sessions.get(session_id), stt, model, clip, typed, request.headers.get("x-fake-transcript"))
        return StreamingResponse(events, media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
