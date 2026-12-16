"""Model provider using the google-genai SDK with function calling.

Written against google-genai 3.10.0. Not run live. Automatic function calling
is switched off: the SDK only reports the calls the model proposes, and the
agent loop runs them through the tool layer.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from google import genai
from google.genai import types

from .base import AssistantMessage, Message, TextDelta, ToolCall, ToolSpec, UserMessage

SYSTEM_PROMPT = """You are the help desk assistant of a public library. You answer by voice-style text:
short, plain sentences, no lists, no markup.

Use the tools for every fact about opening hours, loans and reservations. Do not guess.

Tools that change something return "needs_confirmation" with a summary the first time.
Read the summary to the user and ask for a yes or no. Only after the user says yes,
call the same tool again with exactly the same arguments. The tools enforce this."""


def _declaration(spec: ToolSpec) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=spec.name,
        description=spec.description,
        # A function without parameters is declared by leaving the schema unset.
        parameters_json_schema=spec.parameters if spec.parameters["properties"] else None,
    )


def _content(message: Message) -> types.Content:
    if isinstance(message, UserMessage):
        return types.Content(role="user", parts=[types.Part.from_text(text=message.text)])
    if isinstance(message, AssistantMessage):
        parts = [types.Part.from_text(text=message.text)] if message.text else []
        for call in message.tool_calls:
            # Reuse the part the model sent when there is one: it can carry a
            # thought signature that has to be returned unchanged.
            original = call.raw if isinstance(call.raw, types.Part) else None
            parts.append(original or types.Part.from_function_call(name=call.name, args=call.args))
        return types.Content(role="model", parts=parts)
    return types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(name=r.call.name, response=r.result, id=r.call.call_id)
            for r in message.results
        ],
    )


class GeminiModel:
    def __init__(self, client: genai.Client, model: str) -> None:
        self._client = client
        self._model = model

    def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=[_declaration(spec) for spec in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        stream = self._client.models.generate_content_stream(
            model=self._model,
            contents=[_content(message) for message in messages],
            config=config,
        )
        for chunk in stream:
            if not chunk.candidates or not chunk.candidates[0].content:
                continue
            for part in chunk.candidates[0].content.parts or []:
                if part.function_call is not None:
                    call = part.function_call
                    yield ToolCall(name=call.name or "", args=dict(call.args or {}), call_id=call.id, raw=part)
                elif part.text and not part.thought:
                    yield TextDelta(part.text)
