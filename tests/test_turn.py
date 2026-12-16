"""A whole turn through the API with the fake speech-to-text and the rule agent."""

from __future__ import annotations

from typing import Iterator, Sequence

from fastapi.testclient import TestClient

from server.agent.base import Message, TextDelta, ToolCall, ToolSpec
from server.app import create_app
from server.config import Settings
from server.stt.fake import ROTATION, SCRIPT

from .helpers import events, names, post_audio, post_text, reply, tool_calls


def test_page_and_assets_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Hold to talk" in page.text
    assert page.headers["content-security-policy"] == "default-src 'self'"
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200


def test_spoken_turn_streams_transcript_tool_call_text_and_done(client: TestClient) -> None:
    stream = events(post_audio(client, "hours"))

    assert stream[0] == ("transcript", {"text": SCRIPT["hours"], "source": "speech"})
    assert stream[1] == (
        "tool_call",
        {
            "name": "get_opening_hours",
            "args": {"day": "saturday"},
            "result": {
                "status": "ok",
                "hours": {"saturday": "10:00 to 16:00"},
                "summary": "Opening hours: Saturday 10:00 to 16:00.",
            },
        },
    )
    text_events = stream[2:-1]
    assert len(text_events) > 1, "the reply should arrive as several deltas"
    assert set(names(text_events)) == {"text"}
    assert reply(stream) == "Opening hours: Saturday 10:00 to 16:00."
    assert stream[-1] == ("done", {})


def test_fake_stt_rotates_through_sample_utterances_without_the_header(client: TestClient) -> None:
    transcripts = [events(post_audio(client))[0][1]["text"] for _ in range(len(ROTATION) + 1)]
    assert transcripts == [SCRIPT[key] for key in (*ROTATION, ROTATION[0])]


def test_typed_turn_uses_the_same_path_without_speech_to_text(client: TestClient) -> None:
    stream = events(post_text(client, "Which books do I have on loan?"))
    assert stream[0] == ("transcript", {"text": "Which books do I have on loan?", "source": "text"})
    assert tool_calls(stream) == [("list_loans", "ok")]
    assert "'The Clockmaker's Garden' due 2027-01-08" in reply(stream)
    assert names(stream)[-1] == "done"


def test_renewing_a_loan_takes_two_tool_calls_then_a_confirmed_turn(client: TestClient) -> None:
    proposed = events(post_audio(client, "renew"))
    assert tool_calls(proposed) == [("list_loans", "ok"), ("renew_loan", "needs_confirmation")]
    assert "from 2027-01-08 to 2027-01-22" in reply(proposed)

    confirmed = events(post_audio(client, "yes"))
    assert tool_calls(confirmed) == [("renew_loan", "ok")]
    assert reply(confirmed) == "Renewed 'The Clockmaker's Garden'. It is now due on 2027-01-22."


def test_a_request_the_agent_does_not_understand_gets_the_help_text(client: TestClient) -> None:
    stream = events(post_text(client, "Tell me a joke."))
    assert names(stream) == ["transcript", *["text"] * (len(stream) - 2), "done"]
    assert reply(stream).startswith("I can tell you the opening hours")


def test_unknown_scripted_utterance_is_reported_as_an_error_event(client: TestClient) -> None:
    stream = events(post_audio(client, "nonsense"))
    assert names(stream) == ["error"]
    assert "Unknown scripted utterance" in stream[0][1]["message"]


def test_model_failure_becomes_a_generic_error_event() -> None:
    class BrokenModel:
        def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
            raise RuntimeError("secret internal detail")
            yield  # makes this a generator, as the interface requires

    client = TestClient(create_app(Settings(), model=BrokenModel()))
    stream = events(post_text(client, "What are your opening hours?"))
    assert names(stream) == ["transcript", "error"]
    assert "secret" not in stream[1][1]["message"]
