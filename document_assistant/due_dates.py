"""Date arithmetic and the due dates the chat model can list.

The list joins the calendar with the deadlines of saved letters, and moves
a deadline that comes back every year to its next date after today.
"""

import calendar
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, cast, get_args

from document_assistant.calendar_store import list_calendar_events
from document_assistant.chat_records import CurrentDocument
from document_assistant.document_extraction import (
    CALCULATED_DATE_NOTE,
    DocumentExtraction,
    load_extraction,
    stated_amounts,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    list_saved_extractions,
)

DateUnit = Literal["days", "weeks", "months", "years"]
# Models also send singular or German units, such as "month" or "Monate".
_UNIT_ALIASES = {
    "day": "days",
    "tag": "days",
    "tage": "days",
    "week": "weeks",
    "woche": "weeks",
    "wochen": "weeks",
    "month": "months",
    "monat": "months",
    "monate": "months",
    "year": "years",
    "jahr": "years",
    "jahre": "years",
}


def _date_unit(unit: str) -> DateUnit:
    normalized = unit.strip().lower()
    normalized = _UNIT_ALIASES.get(normalized, normalized)
    if normalized not in get_args(DateUnit):
        raise ValueError(f"Unknown unit {unit!r}; use days, weeks, months, or years.")
    return cast(DateUnit, normalized)


def add_to_date(start: date, amount: int, unit: str) -> date:
    unit = _date_unit(unit)
    if unit == "days":
        return start + timedelta(days=amount)
    if unit == "weeks":
        return start + timedelta(weeks=amount)
    months = amount * 12 if unit == "years" else amount
    month_index = start.month - 1 + months
    year, month = start.year + month_index // 12, month_index % 12 + 1
    # 31 January plus one month is the last day of February.
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


YEARLY_DATE_NOTE = " (comes back every year; the letter shows {written})"
# An insurance renews for another year unless it is cancelled (§ 11 VVG), so
# its cancellation deadline, the end of its period, and its renewal come back
# every year. A right to cancel because of a price rise does not come back.
_YEARLY_DEADLINE = re.compile(
    r"\bcancel|\brenew|\bend of (?:the )?(?:current )?(?:insurance )?(?:period|year)", re.IGNORECASE
)
_ONE_OFF_DEADLINE = re.compile(r"\bincrease|\bprice|\bpremium change|\bdue to\b|\bspecial", re.IGNORECASE)
_YEARLY_DATE_NOTE = re.compile(r" \(comes back every year; the letter shows [\d.]+\)$")


def repeats_yearly(document_type: str, description: str) -> bool:
    """Whether a deadline of a saved letter comes back every year."""
    return (
        document_type == "insurance"
        and bool(_YEARLY_DEADLINE.search(description))
        and not _ONE_OFF_DEADLINE.search(description)
    )


def next_yearly_deadlines(extraction_json: str | None, today: date) -> list[dict]:
    """Each yearly deadline a letter shows only for an earlier year, with its next date.

    For example {"deadline": "Cancellation must be received by this date",
    "letter_shows": "2024-09-30", "next": "2027-09-30"}. The check of an
    answer uses them to send back an answer that gives the past date; the
    passages the grader and the model read stay as the letter has them.
    """
    if not extraction_json:
        return []
    extraction = load_extraction(extraction_json)
    moved = next_yearly_dates(extraction, today)
    return [
        {
            "deadline": _without_note(due.description),
            "letter_shows": due.date,
            "next": moved[due.date].isoformat(),
        }
        for due in extraction.due_dates
        if due.date in moved
    ]


def next_yearly_dates(extraction: DocumentExtraction, today: date) -> dict[str, date]:
    """The past yearly dates of a letter, as ISO dates, and their next dates.

    All of them move by the same number of years: the years the first of
    them, usually the cancellation deadline, needs to reach today. So a
    deadline of 30.09.2024 and the end of the period of 31.12.2024 become
    30.09.2027 and 31.12.2027, one cycle, not 30.09.2027 and 31.12.2026.
    """
    past = []
    for due in extraction.due_dates:
        try:
            written = date.fromisoformat(due.date)
        except ValueError:
            continue
        if written < today and repeats_yearly(extraction.document_type, due.description):
            past.append(written)
    if not past:
        return {}
    first = min(past)
    years = next_yearly_date(first, today).year - first.year
    return {written.isoformat(): add_to_date(written, years, "years") for written in past}


def yearly_deadline_dates(results: list[dict]) -> dict[str, str]:
    """The past yearly deadlines of search_library() results and their next dates."""
    return {
        deadline["letter_shows"]: deadline["next"]
        for result in results
        for deadline in result.get("next_yearly_deadlines", [])
    }


def next_yearly_date(due: date, today: date) -> date:
    """The first date on or after today on due's day and month, counted in years."""
    years = 0
    while add_to_date(due, years, "years") < today:
        years += 1
    return add_to_date(due, years, "years")


def _without_note(description: str) -> str:
    return _YEARLY_DATE_NOTE.sub("", description).removesuffix(CALCULATED_DATE_NOTE)


def collect_due_dates(
    current_document: CurrentDocument | None,
    today: date,
    database_path: Path = DATABASE_PATH,
) -> list[dict]:
    """Calendar events plus due dates of documents not yet in the calendar."""
    items: list[dict] = []
    in_calendar = set()
    for event in list_calendar_events(database_path):
        in_calendar.add((event.document_id, event.due_date.isoformat()))
        in_calendar.add((event.document_id, event.title))
        items.append(
            {
                "date": event.due_date,
                "description": event.title,
                "document": event.filename,
                "page": event.page,
                "in_calendar": True,
                "done": event.done,
            }
        )

    extractions = [
        (document_id, filename, load_extraction(extraction_json))
        for document_id, filename, extraction_json in list_saved_extractions(database_path)
    ]
    if current_document is not None and current_document.extraction is not None:
        extractions.append(
            (
                current_document.document_id,
                current_document.filename,
                current_document.extraction,
            )
        )
    seen = set()
    for document_id, filename, extraction in extractions:
        for due in extraction.due_dates:
            key = (document_id, due.date)
            if key in seen or key in in_calendar or (document_id, _without_note(due.description)) in in_calendar:
                continue
            seen.add(key)
            try:
                due_date = date.fromisoformat(due.date)
            except ValueError:
                continue
            description = due.description
            moved = next_yearly_dates(extraction, today)
            if due.date in moved:
                # A letter may show the deadline of an earlier year; the
                # one that matters is the next one.
                written = due_date
                due_date = moved[due.date]
                description += YEARLY_DATE_NOTE.format(written=f"{written:%d.%m.%Y}")
            items.append(
                {
                    "date": due_date,
                    "description": description,
                    "document": filename,
                    "page": due.page,
                    "in_calendar": False,
                    "done": False,
                    # What is to be paid or agreed to by then, often stated
                    # on another page than the deadline.
                    "amounts": stated_amounts(extraction),
                }
            )
    for item in items:
        item["days_from_today"] = (item["date"] - today).days
    return sorted(items, key=lambda item: item["date"])
