"""In-memory sample data for a fictional library, and the operations on it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

DAYS: tuple[str, ...] = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
RENEWAL_PERIOD = timedelta(days=14)


class ToolError(Exception):
    """A request the tools refuse. The message is written for the user."""


@dataclass
class Loan:
    loan_id: str
    title: str
    due: date
    renewals_left: int


class Library:
    """One member's view of the library. Each session gets its own copy."""

    def __init__(self) -> None:
        self.hours: dict[str, str] = {day: "09:00 to 19:00" for day in DAYS[:5]}
        self.hours["saturday"] = "10:00 to 16:00"
        self.hours["sunday"] = "closed"
        self.loans: dict[str, Loan] = {
            "L-1001": Loan("L-1001", "The Clockmaker's Garden", date(2027, 1, 8), renewals_left=1),
            "L-1002": Loan("L-1002", "Notes on Winter Light", date(2027, 1, 15), renewals_left=0),
        }
        self.catalog: tuple[str, ...] = (
            "The Clockmaker's Garden",
            "Notes on Winter Light",
            "Maps of Small Islands",
            "A Field Guide to Quiet Rivers",
        )
        self.reservations: list[str] = []

    def renewable_loan(self, loan_id: str) -> Loan:
        loan = self.loans.get(loan_id)
        if loan is None:
            raise ToolError(f"There is no loan with the id {loan_id}.")
        if loan.renewals_left == 0:
            raise ToolError(f"'{loan.title}' cannot be renewed again. It is due on {loan.due.isoformat()}.")
        return loan

    def renew(self, loan_id: str) -> Loan:
        loan = self.renewable_loan(loan_id)
        loan.due += RENEWAL_PERIOD
        loan.renewals_left -= 1
        return loan

    def reservable_title(self, title: str) -> str:
        wanted = title.strip().casefold()
        match = next((known for known in self.catalog if known.casefold() == wanted), None)
        if match is None:
            raise ToolError(f"There is no book titled '{title.strip()}' in the catalog.")
        if match in self.reservations:
            raise ToolError(f"You already have a reservation for '{match}'.")
        return match

    def reserve(self, title: str) -> str:
        match = self.reservable_title(title)
        self.reservations.append(match)
        return match
