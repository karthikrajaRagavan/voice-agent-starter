"""The tools the agent can call, and the checks applied to every call.

The confirmation rule lives here, not in the prompt. A tool that changes data
only runs when all of these hold:

1. the same call (same tool, same arguments) was proposed in an earlier turn,
2. the user's message in the current turn is an explicit yes,
3. no other turn came in between.

Anything else returns "needs_confirmation" and changes nothing, whatever the
model asked for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .base import ToolSpec
from .library import DAYS, RENEWAL_PERIOD, Library, ToolError

MAX_ARGUMENT_CHARS = 120

_YES_WORDS = frozenset({"yes", "yeah", "yep", "confirm", "confirmed", "ok", "okay", "sure"})
_NO_WORDS = frozenset({"no", "not", "don't", "cancel", "stop", "wait", "never"})


def is_affirmative(text: str) -> bool:
    """True only for a clear yes. Mixed answers such as "yes, no wait" count as no."""
    lowered = text.lower()
    words = set(re.findall(r"[a-z']+", lowered))
    return bool(words & _YES_WORDS or "go ahead" in lowered) and not words & _NO_WORDS


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    run: Callable[[Library, dict[str, str]], dict[str, Any]]
    # Set for tools that change data: checks the request and describes what
    # would happen, without changing anything.
    preview: Callable[[Library, dict[str, str]], str] | None = None


def validate_args(schema: dict[str, Any], args: object) -> dict[str, str]:
    """Check arguments against the schema subset the tools use (string properties,
    required, enum, no extra keys) and return them as a new dict."""
    if not isinstance(args, dict):
        raise ToolError("Tool arguments must be an object.")
    properties: dict[str, dict[str, Any]] = schema["properties"]
    unknown = sorted(str(name) for name in args if name not in properties)
    if unknown:
        raise ToolError(f"Unexpected argument: {', '.join(unknown)}.")
    missing = [name for name in schema.get("required", []) if name not in args]
    if missing:
        raise ToolError(f"Missing argument: {', '.join(missing)}.")
    for name, value in args.items():
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_ARGUMENT_CHARS:
            raise ToolError(f"Argument '{name}' must be a non-empty string of at most {MAX_ARGUMENT_CHARS} characters.")
        allowed = properties[name].get("enum")
        if allowed is not None and value not in allowed:
            raise ToolError(f"Argument '{name}' must be one of: {', '.join(allowed)}.")
    return dict(args)


def _get_opening_hours(library: Library, args: dict[str, str]) -> dict[str, Any]:
    hours = {day: library.hours[day] for day in ([args["day"]] if "day" in args else DAYS)}
    listed = ", ".join(f"{day.capitalize()} {value}" for day, value in hours.items())
    return {"status": "ok", "hours": hours, "summary": f"Opening hours: {listed}."}


def _list_loans(library: Library, args: dict[str, str]) -> dict[str, Any]:
    loans = [
        {"loan_id": loan.loan_id, "title": loan.title, "due": loan.due.isoformat(), "renewals_left": loan.renewals_left}
        for loan in library.loans.values()
    ]
    listed = ", ".join(f"'{loan['title']}' due {loan['due']}" for loan in loans)
    return {"status": "ok", "loans": loans, "summary": f"You have {len(loans)} loans: {listed}."}


def _preview_renew_loan(library: Library, args: dict[str, str]) -> str:
    loan = library.renewable_loan(args["loan_id"])
    new_due = (loan.due + RENEWAL_PERIOD).isoformat()
    return f"Renew '{loan.title}' and move the due date from {loan.due.isoformat()} to {new_due}."


def _renew_loan(library: Library, args: dict[str, str]) -> dict[str, Any]:
    loan = library.renew(args["loan_id"])
    due = loan.due.isoformat()
    return {
        "status": "ok",
        "loan_id": loan.loan_id,
        "due": due,
        "summary": f"Renewed '{loan.title}'. It is now due on {due}.",
    }


def _preview_reserve_book(library: Library, args: dict[str, str]) -> str:
    return f"Reserve '{library.reservable_title(args['title'])}' for pickup at the main desk."


def _reserve_book(library: Library, args: dict[str, str]) -> dict[str, Any]:
    title = library.reserve(args["title"])
    return {"status": "ok", "title": title, "summary": f"Reserved '{title}'. It will be held at the main desk."}


def _object(properties: dict[str, Any], required: Sequence[str] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


TOOLS: tuple[Tool, ...] = (
    Tool(
        ToolSpec(
            "get_opening_hours",
            "Opening hours of the library. Pass a day for one day, or no arguments for the whole week.",
            _object({"day": {"type": "string", "enum": list(DAYS), "description": "Day of the week, lower case."}}),
        ),
        run=_get_opening_hours,
    ),
    Tool(
        ToolSpec("list_loans", "The member's current loans with loan ids, due dates and renewals left.", _object({})),
        run=_list_loans,
    ),
    Tool(
        ToolSpec(
            "renew_loan",
            "Renew one loan by its loan id. Changes data, so the first call only asks for confirmation.",
            _object({"loan_id": {"type": "string", "description": "Loan id from list_loans, for example L-1001."}}, ["loan_id"]),
        ),
        run=_renew_loan,
        preview=_preview_renew_loan,
    ),
    Tool(
        ToolSpec(
            "reserve_book",
            "Reserve a book by its title. Changes data, so the first call only asks for confirmation.",
            _object({"title": {"type": "string", "description": "Title of the book as the user said it."}}, ["title"]),
        ),
        run=_reserve_book,
        preview=_preview_reserve_book,
    ),
)


class ToolBox:
    """Runs tool calls for one session and enforces the confirmation rule."""

    def __init__(self, library: Library, tools: Sequence[Tool] = TOOLS) -> None:
        self._library = library
        self._tools = {tool.spec.name: tool for tool in tools}
        self._pending: tuple[str, dict[str, str]] | None = None
        self._confirmed = False

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec for tool in self._tools.values())

    def begin_turn(self, user_text: str) -> None:
        """Record what the user said this turn. A pending change survives only if it is a yes."""
        self._confirmed = self._pending is not None and is_affirmative(user_text)
        if not self._confirmed:
            self._pending = None

    def call(self, name: str, args: object) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"status": "error", "summary": f"There is no tool named {name}."}
        try:
            checked = validate_args(tool.spec.parameters, args)
            if tool.preview is None:
                return tool.run(self._library, checked)
            if self._confirmed and self._pending == (name, checked):
                self._pending, self._confirmed = None, False
                return tool.run(self._library, checked)
            summary = tool.preview(self._library, checked)
        except ToolError as error:
            return {"status": "error", "summary": str(error)}
        self._pending, self._confirmed = (name, checked), False
        return {"status": "needs_confirmation", "summary": summary}
