"""Types shared by the agent loop, the tools and the model providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, Sequence


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    call_id: str | None = None
    # The provider's own object for this call. The provider that produced it
    # sends it back unchanged on later requests; nothing else reads it.
    raw: object | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    result: dict[str, Any]


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ToolMessage:
    results: tuple[ToolResult, ...]


Message = UserMessage | AssistantMessage | ToolMessage


class ModelProvider(Protocol):
    def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
        """Run one model step over the conversation so far.

        Yields text as it is produced and any tool calls the model proposes.
        A step that yields no tool call is the final answer for the turn.
        """
        ...
