"""Per-session history is capped, and sessions do not share state."""

from __future__ import annotations

from typing import Iterator, Sequence

from fastapi.testclient import TestClient

from server.agent.base import Message, TextDelta, ToolCall, ToolSpec, UserMessage
from server.app import create_app
from server.config import Settings
from server.sessions import SessionStore

from .helpers import events, post_audio, post_text, tool_calls


class RecordingModel:
    """Answers "ok" and records the user messages it was shown on each step."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
        self.seen.append([m.text for m in messages if isinstance(m, UserMessage)])
        yield TextDelta("ok")


def test_model_sees_only_the_most_recent_turns() -> None:
    model = RecordingModel()
    client = TestClient(create_app(Settings(max_history_turns=3), model=model))
    for number in range(1, 7):
        events(post_text(client, f"question {number}"))

    assert model.seen[2] == ["question 1", "question 2", "question 3"]
    # Three earlier turns plus the current one; question 1 and 2 have been dropped.
    assert model.seen[5] == ["question 3", "question 4", "question 5", "question 6"]


def test_stored_turns_never_exceed_the_cap() -> None:
    store = SessionStore(max_sessions=5, max_turns=2)
    conversation = store.get("session-aaaa").conversation
    for number in range(5):
        list(conversation.run_turn(RecordingModel(), f"question {number}"))
    assert conversation.turn_count == 2


def test_session_store_drops_the_least_recently_used_session() -> None:
    store = SessionStore(max_sessions=2, max_turns=3)
    first, second = store.get("session-aaaa"), store.get("session-bbbb")
    assert store.get("session-aaaa") is first  # touch: bbbb is now the oldest
    store.get("session-cccc")
    assert store.get("session-aaaa") is first
    assert store.get("session-bbbb") is not second


def test_sessions_have_separate_history_and_data(client: TestClient) -> None:
    events(post_audio(client, "reserve", session="session-aaaa"))
    # A yes in another session confirms nothing there.
    assert tool_calls(events(post_audio(client, "yes", session="session-bbbb"))) == []
    assert tool_calls(events(post_audio(client, "yes", session="session-aaaa"))) == [("reserve_book", "ok")]
    # The reservation exists only in the first session.
    assert tool_calls(events(post_audio(client, "reserve", session="session-bbbb"))) == [("reserve_book", "needs_confirmation")]
