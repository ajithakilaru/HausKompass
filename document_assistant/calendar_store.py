"""Deadlines the user confirmed for the calendar, and their reminders."""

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


@dataclass(frozen=True)
class NewCalendarEvent:
    document_id: str
    filename: str
    due_date: date
    title: str
    page: int | None
    remind_days_before: int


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
                remind_days_before, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    event.document_id,
                    event.filename,
                    event.due_date.isoformat(),
                    event.title,
                    event.page,
                    event.remind_days_before,
                    created_at,
                )
                for event in events
            ],
        )
        return connection.total_changes - before


def list_calendar_events(
    database_path: Path = DATABASE_PATH,
    *,
    document_id: str | None = None,
) -> list[CalendarEvent]:
    """Return calendar events by due date, optionally for one document."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT event_id, document_id, filename, due_date, title, page,
                remind_days_before, done
            FROM calendar_events
            WHERE ? IS NULL OR document_id = ?
            ORDER BY due_date, event_id
            """,
            (document_id, document_id),
        ).fetchall()
    return [
        CalendarEvent(
            **(
                dict(row)
                | {
                    "due_date": date.fromisoformat(row["due_date"]),
                    "done": bool(row["done"]),
                }
            )
        )
        for row in rows
    ]


def set_calendar_event_done(
    event_id: int,
    done: bool,
    database_path: Path = DATABASE_PATH,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE calendar_events SET done = ? WHERE event_id = ?",
            (int(done), event_id),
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
