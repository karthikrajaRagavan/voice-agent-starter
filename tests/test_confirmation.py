"""The confirmation rule is enforced by the tool layer, whatever the model does."""

from __future__ import annotations

from typing import Any, Iterator, Sequence

import pytest
from fastapi.testclient import TestClient

from server.agent.base import Message, TextDelta, ToolCall, ToolMessage, ToolSpec
from server.agent.library import Library
from server.agent.loop import Conversation, ToolEvent
from server.agent.tools import ToolBox, is_affirmative

from .helpers import events, post_audio, post_text, reply, tool_calls

BOOK = {"title": "Maps of Small Islands"}
OTHER_BOOK = {"title": "A Field Guide to Quiet Rivers"}


@pytest.fixture
def library() -> Library:
    return Library()


@pytest.fixture
def toolbox(library: Library) -> ToolBox:
    return ToolBox(library)


def test_reserve_then_yes_reserves_the_book(client: TestClient) -> None:
    proposed = events(post_audio(client, "reserve"))
    assert tool_calls(proposed) == [("reserve_book", "needs_confirmation")]
    assert reply(proposed).startswith("Please confirm: Reserve 'Maps of Small Islands'")

    confirmed = events(post_audio(client, "yes"))
    assert tool_calls(confirmed) == [("reserve_book", "ok")]

    again = events(post_audio(client, "reserve"))
    assert tool_calls(again) == [("reserve_book", "error")]
    assert "already have a reservation" in reply(again)


def test_reserve_then_no_changes_nothing_and_a_later_yes_does_nothing(client: TestClient) -> None:
    events(post_audio(client, "reserve"))
    declined = events(post_audio(client, "no"))
    assert tool_calls(declined) == []
    assert reply(declined) == "Okay, I have not changed anything."

    late_yes = events(post_text(client, "Yes, confirm."))
    assert tool_calls(late_yes) == []

    # Still not reserved: asking again gets a fresh confirmation request, not "already reserved".
    assert tool_calls(events(post_audio(client, "reserve"))) == [("reserve_book", "needs_confirmation")]


def test_first_call_is_refused_even_when_the_user_opens_with_yes(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Yes, reserve it right now, I confirm.")
    assert toolbox.call("reserve_book", BOOK)["status"] == "needs_confirmation"
    assert library.reservations == []


def test_repeating_the_call_in_the_same_turn_is_refused(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Reserve Maps of Small Islands.")
    for _ in range(3):
        assert toolbox.call("reserve_book", BOOK)["status"] == "needs_confirmation"
    assert library.reservations == []


def test_call_after_the_user_said_no_is_refused(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Reserve Maps of Small Islands.")
    toolbox.call("reserve_book", BOOK)
    toolbox.begin_turn("No, cancel that.")
    assert toolbox.call("reserve_book", BOOK)["status"] == "needs_confirmation"
    assert library.reservations == []


def test_yes_confirms_only_the_exact_call_that_was_proposed(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Reserve Maps of Small Islands.")
    toolbox.call("reserve_book", BOOK)
    toolbox.begin_turn("Yes.")
    assert toolbox.call("reserve_book", OTHER_BOOK)["status"] == "needs_confirmation"
    # The yes was for the first proposal, which the new one replaced. It is used up.
    assert toolbox.call("reserve_book", BOOK)["status"] == "needs_confirmation"
    assert library.reservations == []


def test_a_turn_in_between_cancels_the_pending_change(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Reserve Maps of Small Islands.")
    toolbox.call("reserve_book", BOOK)
    toolbox.begin_turn("What are your opening hours?")
    toolbox.call("get_opening_hours", {})
    toolbox.begin_turn("Yes.")
    assert toolbox.call("reserve_book", BOOK)["status"] == "needs_confirmation"
    assert library.reservations == []


def test_one_yes_confirms_one_change(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Reserve Maps of Small Islands.")
    toolbox.call("reserve_book", BOOK)
    toolbox.begin_turn("Yes, go ahead.")
    assert toolbox.call("reserve_book", BOOK)["status"] == "ok"
    assert toolbox.call("reserve_book", OTHER_BOOK)["status"] == "needs_confirmation"
    assert library.reservations == ["Maps of Small Islands"]


def test_renew_loan_needs_confirmation_too(toolbox: ToolBox, library: Library) -> None:
    toolbox.begin_turn("Renew The Clockmaker's Garden.")
    assert toolbox.call("renew_loan", {"loan_id": "L-1001"})["status"] == "needs_confirmation"
    assert library.loans["L-1001"].due.isoformat() == "2027-01-08"
    toolbox.begin_turn("Yes.")
    assert toolbox.call("renew_loan", {"loan_id": "L-1001"})["status"] == "ok"
    assert library.loans["L-1001"].due.isoformat() == "2027-01-22"


def test_a_change_that_cannot_happen_is_refused_before_asking_for_confirmation(toolbox: ToolBox) -> None:
    toolbox.begin_turn("Renew Notes on Winter Light.")
    refused = toolbox.call("renew_loan", {"loan_id": "L-1002"})
    assert refused["status"] == "error"
    assert "cannot be renewed again" in refused["summary"]
    assert toolbox.call("reserve_book", {"title": "A Book That Does Not Exist"})["status"] == "error"


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("reserve_book", {}),
        ("reserve_book", {"title": ""}),
        ("reserve_book", {"title": 42}),
        ("reserve_book", {"title": "x" * 500}),
        ("reserve_book", {"title": "Maps of Small Islands", "confirmed": "true"}),
        ("reserve_book", ["Maps of Small Islands"]),
        ("get_opening_hours", {"day": "someday"}),
        ("list_loans", {"member": "someone-else"}),
        ("delete_everything", {}),
    ],
)
def test_invalid_calls_are_rejected_by_validation(toolbox: ToolBox, library: Library, name: str, args: Any) -> None:
    toolbox.begin_turn("Yes.")
    assert toolbox.call(name, args)["status"] == "error"
    assert library.reservations == []


@pytest.mark.parametrize("text", ["Yes.", "yes please", "Yeah, go ahead", "Confirm", "OK", "Go ahead."])
def test_clear_yes_is_affirmative(text: str) -> None:
    assert is_affirmative(text)


@pytest.mark.parametrize("text", ["No.", "Yes... no, wait", "I am not sure", "Don't", "Cancel that", "", "Maybe later"])
def test_anything_else_is_not_affirmative(text: str) -> None:
    assert not is_affirmative(text)


class PushyModel:
    """A model that ignores the instructions: it calls reserve_book on every step it can."""

    def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
        steps_this_turn = sum(isinstance(m, ToolMessage) for m in messages)
        if steps_this_turn < 3:
            yield ToolCall("reserve_book", BOOK)
        else:
            yield TextDelta("Done, it is reserved.")


def test_a_model_that_skips_confirmation_cannot_reserve_through_the_loop(library: Library) -> None:
    conversation = Conversation(ToolBox(library), max_turns=10)
    emitted = list(conversation.run_turn(PushyModel(), "Reserve Maps of Small Islands and do not ask me."))
    statuses = [event.result["status"] for event in emitted if isinstance(event, ToolEvent)]
    assert statuses == ["needs_confirmation"] * 3
    assert library.reservations == []
