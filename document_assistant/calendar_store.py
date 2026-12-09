"""Deadlines the user confirmed for the calendar, and their reminders.

A deadline happens once, or repeats every week or every month, like a
monthly payment. A repeating deadline is one row: due_date is its first
date, and done_through the last date marked done. It is listed with its
next date still open, from today on, so a repetition that was not marked
done is not overdue: the next one is shown instead.
"""

import calendar
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    initialize_database,
)

REMINDER_DAY_OPTIONS = [1, 3, 7, 14]
DEFAULT_REMINDER_DAYS = 7

# How often a deadline happens; the values are stored.
ONCE = ""
WEEKLY = "weekly"
MONTHLY = "monthly"
REPEAT_OPTIONS = (ONCE, WEEKLY, MONTHLY)


def add_months(day: date, months: int) -> date:
    """The same day months later; the last day of a shorter month instead."""
    month_index = day.year * 12 + day.month - 1 + months
    year, month = divmod(month_index, 12)
    last_day = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last_day))


def repetition(first: date, repeats: str, number: int) -> date:
    """The date of repetition number (0 is the first date itself)."""
    if repeats == WEEKLY:
        return first + timedelta(weeks=number)
    if repeats == MONTHLY:
        return add_months(first, number)
    raise ValueError(f"A deadline that repeats {repeats!r} has no repetitions.")


def first_repetition_from(first: date, repeats: str, day: date) -> date:
    """The first repetition on or after day."""
    if day <= first:
        return first
    if repeats == WEEKLY:
        number = -(-(day - first).days // 7)
    else:
        number = (day.year - first.year) * 12 + day.month - first.month
        if add_months(first, number) < day:
            number += 1
    return repetition(first, repeats, number)


@dataclass(frozen=True)
class NewCalendarEvent:
    document_id: str
    filename: str
    due_date: date
    title: str
    page: int | None
    remind_days_before: int
    repeats: str = ONCE


@dataclass(frozen=True)
class CalendarEvent:
    event_id: int
    document_id: str
    filename: str
    due_date: date
    title: str
    page: int | None
    remind_days_before: int
    done: bool
    # More days before the due date on which a reminder is wanted, for the calendar file.
    extra_reminder_days: tuple[int, ...] = ()
    # Of an entry that is not a row of calendar_events: its ID in a calendar file.
    uid: str = ""
    # A repeating deadline: how often, its first date, and the last date
    # marked done. due_date is then its next date still open.
    repeats: str = ONCE
    first_date: date | None = None
    done_through: date | None = None
    # When it, or its latest date, was marked done (UTC); None for one marked before this was kept.
    done_at: str | None = None

    def dates_between(self, start: date, end: date) -> Iterator[date]:
        """The dates of this deadline from start to end, both included."""
        if not self.repeats:
            if start <= self.due_date <= end:
                yield self.due_date
            return
        first = self.first_date or self.due_date
        day = first_repetition_from(first, self.repeats, start)
        while day <= end:
            yield day
            day = first_repetition_from(first, self.repeats, day + timedelta(days=1))

    @property
    def reminder_date(self) -> date:
        """The first day the reminder is shown."""
        return self.due_date - timedelta(days=self.remind_days_before)

    def days_until(self, today: date) -> int:
        return (self.due_date - today).days

    def needs_reminder(self, today: date) -> bool:
        """Open deadlines that are overdue or inside their reminder window."""
        return not self.done and self.days_until(today) <= self.remind_days_before


def add_calendar_events(
    events: list[NewCalendarEvent],
    database_path: Path = DATABASE_PATH,
) -> int:
    """Add events and return how many were new."""
    initialize_database(database_path)
    created_at = datetime.now(UTC).isoformat()
    with closing(_connect(database_path)) as connection, connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO calendar_events (
                document_id, filename, due_date, title, page,
                remind_days_before, repeats, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    event.document_id,
                    event.filename,
                    event.due_date.isoformat(),
                    event.title,
                    event.page,
                    event.remind_days_before,
                    event.repeats,
                    created_at,
                )
                for event in events
            ],
        )
        return connection.total_changes - before


def _event_from_row(row, today: date) -> CalendarEvent:
    values = dict(row) | {"done": bool(row["done"])}
    first = date.fromisoformat(row["due_date"])
    done_through = date.fromisoformat(row["done_through"]) if row["done_through"] else None
    if not row["repeats"]:
        return CalendarEvent(**(values | {"due_date": first, "done_through": None}))
    open_from = max(today, done_through + timedelta(days=1)) if done_through else today
    return CalendarEvent(
        **(
            values
            | {
                "due_date": first_repetition_from(first, row["repeats"], open_from),
                "first_date": first,
                "done_through": done_through,
            }
        )
    )


def list_calendar_events(
    database_path: Path = DATABASE_PATH,
    *,
    document_id: str | None = None,
    today: date | None = None,
) -> list[CalendarEvent]:
    """Return calendar events by due date, optionally for one document.

    A repeating deadline comes with its next date still open on or after today.
    """
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT event_id, document_id, filename, due_date, title, page,
                remind_days_before, done, repeats, done_through, done_at
            FROM calendar_events
            WHERE ? IS NULL OR document_id = ?
            """,
            (document_id, document_id),
        ).fetchall()
    today = today or date.today()
    return sorted(
        (_event_from_row(row, today) for row in rows),
        key=lambda event: (event.due_date, event.event_id),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def set_calendar_event_done(
    event_id: int,
    done: bool,
    database_path: Path = DATABASE_PATH,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE calendar_events SET done = ?, done_at = ? WHERE event_id = ?",
            (int(done), _now() if done else None, event_id),
        )


def set_repetition_done(
    event_id: int,
    day: date,
    database_path: Path = DATABASE_PATH,
) -> None:
    """Mark a repeating deadline done up to and including day; the next date stays open."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE calendar_events SET done_through = ?, done_at = ? WHERE event_id = ? AND repeats != ''",
            (day.isoformat(), _now(), event_id),
        )


def delete_calendar_event(
    event_id: int,
    database_path: Path = DATABASE_PATH,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "DELETE FROM calendar_events WHERE event_id = ?", (event_id,)
        )


def _ics_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


def _alarm_trigger(days_before: int) -> str:
    # All-day events start at midnight; ring at 09:00 days_before days earlier.
    whole_days = days_before - 1
    return f"-P{whole_days}DT15H" if whole_days else "-PT15H"


def _repeat_rule(event: CalendarEvent) -> str:
    """The RRULE of a repeating deadline, starting at its next open date."""
    if event.repeats == WEEKLY:
        return "RRULE:FREQ=WEEKLY"
    day = (event.first_date or event.due_date).day
    if day <= 28:
        return f"RRULE:FREQ=MONTHLY;BYMONTHDAY={day}"
    # The 29th to the 31st: the last of those days a month has, as add_months.
    days = ",".join(str(number) for number in range(28, day + 1))
    return f"RRULE:FREQ=MONTHLY;BYMONTHDAY={days};BYSETPOS=-1"


def calendar_ics(events: list[CalendarEvent]) -> str:
    """Export open events as an iCalendar file with a reminder alarm each.

    Imported into a phone or desktop calendar, the alarms remind the user
    even when this app is not running.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//HausKompass//Deadline calendar//EN",
        "CALSCALE:GREGORIAN",
    ]
    for event in events:
        if event.done:
            continue
        page = f", page {event.page}" if event.page else ""
        lines += [
            "BEGIN:VEVENT",
            f"UID:{event.uid or f'hauskompass-{event.event_id}@localhost'}",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{event.due_date:%Y%m%d}",
            f"SUMMARY:{_ics_text(event.title)}",
            f"DESCRIPTION:{_ics_text(f'From {event.filename}{page}')}",
        ]
        if event.repeats:
            lines.append(_repeat_rule(event))
        for days in (event.remind_days_before, *event.extra_reminder_days):
            lines += [
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                f"DESCRIPTION:{_ics_text(event.title)}",
                f"TRIGGER:{_alarm_trigger(days)}",
                "END:VALARM",
            ]
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
