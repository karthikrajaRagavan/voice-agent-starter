"""The agent loop: the model proposes tool calls or an answer, the code runs the tools."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterator

from .base import AssistantMessage, Message, ModelProvider, TextDelta, ToolCall, ToolMessage, ToolResult, UserMessage
from .tools import ToolBox

MAX_STEPS = 6
FALLBACK_ANSWER = "I could not finish that request. Please try again."


@dataclass(frozen=True)
class ToolEvent:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


class Conversation:
    """One session's history and tools. History is capped at `max_turns` whole turns."""

    def __init__(self, toolbox: ToolBox, max_turns: int) -> None:
        self._toolbox = toolbox
        self._turns: deque[list[Message]] = deque(maxlen=max_turns)

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    def run_turn(self, model: ModelProvider, user_text: str) -> Iterator[TextDelta | ToolEvent]:
        self._toolbox.begin_turn(user_text)
        history = [message for turn in self._turns for message in turn]
        turn: list[Message] = [UserMessage(user_text)]
        text, calls = "", list[ToolCall]()
        for _ in range(MAX_STEPS):
            text, calls = "", []
            for item in model.step([*history, *turn], self._toolbox.specs):
                if isinstance(item, ToolCall):
                    calls.append(item)
                else:
                    text += item.text
                    yield item
            if text or calls:
                turn.append(AssistantMessage(text, tuple(calls)))
            if not calls:
                break
            results = []
            for call in calls:
                result = self._toolbox.call(call.name, call.args)
                results.append(ToolResult(call, result))
                yield ToolEvent(call.name, call.args, result)
            turn.append(ToolMessage(tuple(results)))
            if text:
                yield TextDelta("\n")
        if calls or not text:  # step limit reached, or the model returned nothing
            turn.append(AssistantMessage(FALLBACK_ANSWER))
            yield TextDelta(FALLBACK_ANSWER)
        self._turns.append(turn)
