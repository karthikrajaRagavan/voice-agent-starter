"""Deterministic keyword-based stand-in for a model, so the app and tests run offline.

It follows the same contract as a real model: it only proposes tool calls and
words. It has no access to the data and cannot skip the checks in the tools.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from .base import Message, TextDelta, ToolCall, ToolMessage, ToolSpec, UserMessage
from .library import DAYS
from .tools import is_affirmative

HELP = "I can tell you the opening hours, list your loans, renew a loan or reserve a book."
_RESERVE = re.compile(r"\breserve\s+(?:a copy of\s+|the book\s+)?(.+?)(?:,?\s*please)?[\s.?!]*$", re.IGNORECASE)
_HOURS_WORDS = frozenset({"hours", "open", "opening", "close", "closing"})
_LOAN_WORDS = frozenset({"loan", "loans", "borrowed", "due"})


def _speak(text: str) -> Iterator[TextDelta]:
    for chunk in re.findall(r"\S+\s*", text):
        yield TextDelta(chunk)


def _awaiting_confirmation(earlier: Sequence[Message]) -> ToolCall | None:
    """The change proposed in the previous turn, if it is still waiting for a yes."""
    for message in reversed(earlier):
        if isinstance(message, UserMessage):
            return None
        if isinstance(message, ToolMessage):
            waiting = [r.call for r in message.results if r.result["status"] == "needs_confirmation"]
            return waiting[-1] if waiting else None
    return None


class RuleModel:
    def step(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[TextDelta | ToolCall]:
        last = messages[-1]
        if isinstance(last, UserMessage):
            yield from self._on_user(last.text, messages[:-1])
        elif isinstance(last, ToolMessage):
            user_text = next(m.text for m in reversed(messages) if isinstance(m, UserMessage))
            yield from self._on_results(user_text, last)

    def _on_user(self, text: str, earlier: Sequence[Message]) -> Iterator[TextDelta | ToolCall]:
        words = set(re.findall(r"[a-z']+", text.lower()))
        waiting = _awaiting_confirmation(earlier)
        reserve = _RESERVE.search(text)
        if waiting is not None and is_affirmative(text):
            yield waiting  # repeat the proposed call unchanged; the tool layer decides whether it runs
        elif "renew" in words:
            yield ToolCall("list_loans", {})  # the loan id is looked up from the title in the next step
        elif reserve:
            yield ToolCall("reserve_book", {"title": reserve.group(1)})
        elif words & _HOURS_WORDS:
            day = next((day for day in DAYS if day in words), None)
            yield ToolCall("get_opening_hours", {"day": day} if day else {})
        elif words & _LOAN_WORDS:
            yield ToolCall("list_loans", {})
        elif waiting is not None:
            yield from _speak("Okay, I have not changed anything.")
        else:
            yield from _speak(HELP)

    def _on_results(self, user_text: str, message: ToolMessage) -> Iterator[TextDelta | ToolCall]:
        result = message.results[-1]
        if result.call.name == "list_loans" and "renew" in user_text.lower():
            named = [loan for loan in result.result["loans"] if loan["title"].lower() in user_text.lower()]
            if named:
                yield ToolCall("renew_loan", {"loan_id": named[0]["loan_id"]})
            else:
                yield from _speak(f"Which loan would you like to renew? {result.result['summary']}")
        elif result.result["status"] == "needs_confirmation":
            yield from _speak(f"Please confirm: {result.result['summary']} Say yes to go ahead, or no to cancel.")
        else:
            yield from _speak(result.result["summary"])
