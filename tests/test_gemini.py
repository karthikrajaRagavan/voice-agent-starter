"""Request and response mapping of the Gemini provider, with a stubbed SDK client.

These tests build real SDK types but make no network call. They do not show
that the live API accepts the request or that a model follows the prompt.
"""

from __future__ import annotations

from typing import Any

import pytest
from google.genai import types

from server.agent import build_model
from server.agent.base import AssistantMessage, TextDelta, ToolCall, ToolMessage, ToolResult, UserMessage
from server.agent.gemini import GeminiModel
from server.agent.library import Library
from server.agent.loop import Conversation, ToolEvent
from server.agent.tools import TOOLS, ToolBox
from server.config import Settings

SPECS = tuple(tool.spec for tool in TOOLS)


def chunk(*parts: types.Part) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))]
    )


def call_part(name: str, args: dict[str, Any], call_id: str = "call-1") -> types.Part:
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=call_id), thought_signature=b"sig")


class StubModels:
    def __init__(self, responses: list[list[types.GenerateContentResponse]]) -> None:
        self._responses = iter(responses)
        self.requests: list[dict[str, Any]] = []

    def generate_content_stream(
        self, *, model: str, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> list[types.GenerateContentResponse]:
        self.requests.append({"model": model, "contents": contents, "config": config})
        return next(self._responses)


class StubClient:
    def __init__(self, *responses: list[types.GenerateContentResponse]) -> None:
        self.models = StubModels(list(responses))


def test_tools_are_declared_and_automatic_function_calling_is_off() -> None:
    client = StubClient([chunk(types.Part(text="Hello."))])
    list(GeminiModel(client, "some-model").step([UserMessage("Hi")], SPECS))

    request = client.models.requests[0]
    assert request["model"] == "some-model"
    config = request["config"]
    assert config.automatic_function_calling.disable is True
    assert "needs_confirmation" in config.system_instruction
    declarations = {d.name: d for d in config.tools[0].function_declarations}
    assert list(declarations) == ["get_opening_hours", "list_loans", "renew_loan", "reserve_book"]
    assert declarations["reserve_book"].parameters_json_schema == {
        "type": "object",
        "properties": {"title": {"type": "string", "description": "Title of the book as the user said it."}},
        "required": ["title"],
    }
    assert declarations["list_loans"].parameters_json_schema is None
    assert all(d.description for d in declarations.values())


def test_stream_is_mapped_to_text_deltas_and_tool_calls() -> None:
    proposed = call_part("reserve_book", {"title": "Maps of Small Islands"})
    client = StubClient(
        [
            chunk(types.Part(text="hidden reasoning", thought=True)),
            chunk(types.Part(text="Let me ")),
            chunk(types.Part(text="check."), proposed),
            types.GenerateContentResponse(candidates=None),  # for example a usage-only chunk
        ]
    )

    items = list(GeminiModel(client, "some-model").step([UserMessage("Reserve it")], SPECS))

    assert items == [
        TextDelta("Let me "),
        TextDelta("check."),
        ToolCall("reserve_book", {"title": "Maps of Small Islands"}, call_id="call-1"),
    ]
    assert items[2].raw is proposed


def test_history_is_mapped_to_contents_and_keeps_the_original_call_part() -> None:
    proposed = call_part("get_opening_hours", {"day": "monday"}, call_id="call-7")
    with_raw = ToolCall("get_opening_hours", {"day": "monday"}, call_id="call-7", raw=proposed)
    without_raw = ToolCall("list_loans", {})
    messages = [
        UserMessage("When are you open on Monday, and what do I have on loan?"),
        AssistantMessage("One moment.", (with_raw, without_raw)),
        ToolMessage((ToolResult(with_raw, {"status": "ok"}), ToolResult(without_raw, {"status": "ok", "loans": []}))),
    ]
    client = StubClient([chunk(types.Part(text="Done."))])

    list(GeminiModel(client, "some-model").step(messages, SPECS))

    user, model, results = client.models.requests[0]["contents"]
    assert (user.role, user.parts[0].text) == ("user", "When are you open on Monday, and what do I have on loan?")
    assert model.role == "model"
    assert model.parts[0].text == "One moment."
    assert model.parts[1] is proposed and model.parts[1].thought_signature == b"sig"
    assert model.parts[2].function_call.name == "list_loans"
    assert model.parts[2].function_call.args == {}
    assert results.role == "user"
    first, second = (part.function_response for part in results.parts)
    assert (first.name, first.id, first.response) == ("get_opening_hours", "call-7", {"status": "ok"})
    assert (second.name, second.id, second.response) == ("list_loans", None, {"status": "ok", "loans": []})


def test_agent_loop_runs_a_proposed_call_and_sends_the_result_back() -> None:
    client = StubClient(
        [chunk(call_part("get_opening_hours", {"day": "sunday"}))],
        [chunk(types.Part(text="We are closed on Sunday."))],
    )
    conversation = Conversation(ToolBox(Library()), max_turns=10)

    emitted = list(conversation.run_turn(GeminiModel(client, "some-model"), "Are you open on Sunday?"))

    assert emitted == [
        ToolEvent(
            "get_opening_hours",
            {"day": "sunday"},
            {"status": "ok", "hours": {"sunday": "closed"}, "summary": "Opening hours: Sunday closed."},
        ),
        TextDelta("We are closed on Sunday."),
    ]
    second_request = client.models.requests[1]["contents"]
    assert [content.role for content in second_request] == ["user", "model", "user"]
    assert second_request[2].parts[0].function_response.response["hours"] == {"sunday": "closed"}


def test_gemini_provider_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_model(Settings(agent_provider="gemini"))
