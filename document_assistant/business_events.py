"""The deadlines and actions of a business workspace, and what a person did with each.

An event is one thing to do by a day, found in a business document
(business_event_detection.py): pay an invoice, answer the tax office,
cancel before a contract renews. It keeps the document and the line it
comes from, and says how its date came about: stated in the document,
calculated from terms in it, calculated by a legal rule
(business_rules.py), or set by a person.

An event has a key that names the thing itself, so finding it again, in
the same document or in a second file of it, adds nothing: one event,
one set of reminders. A person can complete, dismiss, snooze, or
reschedule an event; each of these is a row of the history.

Reminders are the calendar's (calendar_store.py): an event is shown from
the first of its reminder days on, in the app, and can be downloaded as a
calendar file. The app itself sends nothing to anyone.

Everything is in the database of the workspace the document is in.
"""

import json
from collections.abc import Collection, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from document_assistant import database
from document_assistant.calendar_store import CalendarEvent
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    _workspace_of,
    initialize_database,
    resolve_database_path,
)

INVOICE_PAYMENT = "invoice_payment"
CUSTOMER_PAYMENT = "customer_payment"
INSURANCE_RENEWAL = "insurance_renewal"
CANCELLATION = "cancellation"
LEASE_DATE = "lease_date"
TERM_END = "term_end"
TAX_PAYMENT = "tax_payment"
TAX_RESPONSE = "tax_response"
OBJECTION_PERIOD = "objection_period"
AUTHORITY_REQUEST = "authority_request"
PRICE_ADJUSTMENT = "price_adjustment"
CONTRACT_PAYMENT = "contract_payment"
DOCUMENT_REQUEST = "document_request"
# In English; translated where they are shown.
TYPE_LABELS = {
    INVOICE_PAYMENT: "Supplier invoice to pay",
    CUSTOMER_PAYMENT: "Customer invoice awaiting payment",
    INSURANCE_RENEWAL: "Insurance renews",
    CANCELLATION: "Last day to cancel",
    LEASE_DATE: "Commercial lease date",
    TERM_END: "Minimum term ends",
    TAX_PAYMENT: "Payment to the tax office",
    TAX_RESPONSE: "Reply to the tax office",
    OBJECTION_PERIOD: "Objection period (Einspruch)",
    AUTHORITY_REQUEST: "Request of an authority",
    PRICE_ADJUSTMENT: "Price changes",
    CONTRACT_PAYMENT: "Payment under a contract",
    DOCUMENT_REQUEST: "Request in a document",
}
REQUIRED = "required"
SUGGESTED = "suggested"
ACTION_KIND_LABELS = {REQUIRED: "Required", SUGGESTED: "Suggested"}
# What to do, and whether the document requires it or the app only suggests it.
ACTIONS = {
    INVOICE_PAYMENT: (REQUIRED, "Pay the invoice, then set its payment status."),
    CUSTOMER_PAYMENT: (SUGGESTED, "Check whether the customer has paid; if not, remind them."),
    INSURANCE_RENEWAL: (SUGGESTED, "Decide whether to keep the insurance before it renews."),
    CANCELLATION: (SUGGESTED, "If you want to cancel, your notice must arrive by this day."),
    LEASE_DATE: (SUGGESTED, "Check what the lease says about this date."),
    TERM_END: (SUGGESTED, "Decide whether to keep the contract after its minimum term."),
    TAX_PAYMENT: (REQUIRED, "Pay the amount to the tax office."),
    TAX_RESPONSE: (REQUIRED, "Send the tax office what the letter asks for."),
    OBJECTION_PERIOD: (
        SUGGESTED,
        "If you disagree with the notice, your objection must reach the tax office by this day.",
    ),
    AUTHORITY_REQUEST: (REQUIRED, "Do what the letter asks for by this day."),
    PRICE_ADJUSTMENT: (SUGGESTED, "Check the new price and what the document says about your options."),
    CONTRACT_PAYMENT: (REQUIRED, "Pay the amount the contract names by this day."),
    DOCUMENT_REQUEST: (REQUIRED, "Do what the document asks for by this day."),
}

STATED = "stated"
CALCULATED = "calculated"
LEGAL_RULE = "legal_rule"
SET_BY_USER = "set_by_user"
BASIS_LABELS = {
    STATED: "Date stated in the document",
    CALCULATED: "Date calculated from terms in the document",
    LEGAL_RULE: "Date calculated by a legal rule",
    SET_BY_USER: "Date set by you",
}

HIGH = "high"
MEDIUM = "medium"
LOW = "low"
PRIORITY_LABELS = {HIGH: "High priority", MEDIUM: "Medium priority", LOW: "Low priority"}

TO_DO = "open"
SNOOZED = "snoozed"
DISMISSED = "dismissed"
COMPLETED = "completed"
STATUS_LABELS = {TO_DO: "To do", SNOOZED: "Snoozed", DISMISSED: "Dismissed", COMPLETED: "Completed"}

# Days before the due date on which a reminder can start.
REMINDER_OFFSET_OPTIONS = (1, 3, 7, 14, 30)
DEFAULT_OFFSETS = (7, 1)
URGENT_OFFSETS = (14, 7, 1)
EARLY_OFFSETS = (30, 7)

# What is unsure about an event. In English; translated where they are shown.
FLAG_RECEIPT = (
    "The day you received the notice is not known. The period is counted from "
    "the date of the notice; if it was posted later, it ends later."
)
FLAG_NO_NOTICE_DATE = (
    "The notice names an objection, but its date was not found, so no deadline was calculated. Set the date yourself."
)
FLAG_NO_RULE = (
    "The notice is dated before 2025. The app has no checked rule for that time, so no deadline was calculated."
)
FLAG_REGIONAL = "Public holidays of single states are not considered."
FLAG_NO_NOTICE_PERIOD = "The document names no period of notice, so no last day to cancel was calculated."
FLAG_YEARLY = (
    "The document shows this date for an earlier year. The next yearly date is "
    "assumed, because the document says the contract renews."
)
FLAG_REVIEW = "The document is marked “Needs review”: check its category first."
FLAG_TERM = "Calculated from a date and a period stated in the document; check the contract."
FLAG_PAYMENT_TERM = "Calculated from the payment term and the invoice date."
FLAGS = (
    FLAG_RECEIPT,
    FLAG_NO_NOTICE_DATE,
    FLAG_NO_RULE,
    FLAG_REGIONAL,
    FLAG_NO_NOTICE_PERIOD,
    FLAG_YEARLY,
    FLAG_REVIEW,
    FLAG_TERM,
    FLAG_PAYMENT_TERM,
)

# What a person can do wrong. In English; translated where they are shown.
NOT_SAVED = "This event is no longer saved."
CLOSED = "This event is closed. Reopen it first."
SNOOZE_IN_PAST = "Choose a day after today."
BAD_OFFSETS = "Choose reminder days from the list."
PROBLEMS = (NOT_SAVED, CLOSED, SNOOZE_IN_PAST, BAD_OFFSETS)
# What the history calls a change, and the note of a change the app made itself.
CHANGE_LABELS = {
    "status": "Status",
    "due_date": "Due date",
    "snoozed_until": "Snoozed until",
    "reminder_offsets": "Reminders (days before)",
    "responsible": "Responsible",
    "priority": "Priority",
}
PAID_NOTE = "The invoice was marked as paid."
# The events that ask for an invoice to be paid; Done on one records the payment (business_actions_ui.py).
PAYMENT_EVENTS = (INVOICE_PAYMENT, CUSTOMER_PAYMENT)


class EventError(ValueError):
    """What was asked cannot be done with this event; the message says why."""


@dataclass(frozen=True)
class NewEvent:
    """An event as it was found, before it is stored."""

    # Names the thing itself: finding it again adds nothing.
    key: str
    event_type: str
    document_id: str
    filename: str
    # Who or what it is about, such as a party and a number; shown beside the type.
    subject: str
    page: int | None
    # The line of the document the event comes from.
    passage: str
    # The day the period starts from, such as the date of an invoice or a notice.
    trigger_date: date | None
    # None when a date could not be found or calculated; the flags say why.
    due_date: date | None
    date_basis: str
    priority: str = MEDIUM
    # 0 to 1: how sure the date is.
    confidence: float = 0.9
    reminder_offsets: tuple[int, ...] = DEFAULT_OFFSETS
    rule_id: str = ""
    rule_version: str = ""
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BusinessEvent:
    event_id: int
    key: str
    event_type: str
    # The business workspace the event belongs to.
    workspace_id: str
    document_id: str
    filename: str
    subject: str
    page: int | None
    passage: str
    trigger_date: date | None
    due_date: date | None
    date_basis: str
    action_kind: str
    priority: str
    confidence: float
    status: str
    snoozed_until: date | None
    reminder_offsets: tuple[int, ...]
    responsible: str
    rule_id: str = ""
    rule_version: str = ""
    flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def action(self) -> str:
        """What to do, in English."""
        return ACTIONS[self.event_type][1]

    def status_on(self, today: date) -> str:
        """The status as it counts today: a snooze that has run out is over."""
        if self.status == SNOOZED and (self.snoozed_until is None or self.snoozed_until <= today):
            return TO_DO
        return self.status

    def days_until(self, today: date) -> int | None:
        return (self.due_date - today).days if self.due_date else None

    @property
    def reminder_dates(self) -> list[date]:
        """The days a reminder starts, the earliest first."""
        if self.due_date is None:
            return []
        return sorted(self.due_date - timedelta(days=offset) for offset in self.reminder_offsets)

    def needs_reminder(self, today: date) -> bool:
        """To do, and overdue or inside its earliest reminder window: shown once, however many reminders."""
        days = self.days_until(today)
        return self.status_on(today) == TO_DO and days is not None and days <= max(self.reminder_offsets, default=0)

    def needs_attention(self, today: date) -> bool:
        """To do, and unsure or without a date: a person has to look."""
        return self.status_on(today) == TO_DO and (self.due_date is None or bool(self.flags))


@dataclass(frozen=True)
class EventChange:
    changed_at: str
    change: str
    old_value: str
    new_value: str
    note: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _day(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


def _record(row: database.Row) -> BusinessEvent:
    return BusinessEvent(
        event_id=row["event_id"],
        key=row["event_key"],
        event_type=row["event_type"],
        workspace_id=row["workspace_id"],
        document_id=row["document_id"],
        filename=row["filename"],
        subject=row["subject"],
        page=row["page"],
        passage=row["passage"],
        trigger_date=_day(row["trigger_date"]),
        due_date=_day(row["due_date"]),
        date_basis=row["date_basis"],
        action_kind=row["action_kind"],
        priority=row["priority"],
        confidence=row["confidence"],
        status=row["status"],
        snoozed_until=_day(row["snoozed_until"]),
        reminder_offsets=tuple(json.loads(row["reminder_offsets"])),
        responsible=row["responsible"],
        rule_id=row["rule_id"],
        rule_version=row["rule_version"],
        flags=tuple(json.loads(row["flags_json"])),
    )


def workspace_id_of(database_path: Path = DATABASE_PATH) -> str:
    """The ID of the business workspace a database belongs to; empty for any other database."""
    found = _workspace_of(resolve_database_path(database_path))
    return found[1] if found else ""


def add_events(events: list[NewEvent], responsible: str = "", database_path: Path = DATABASE_PATH) -> int:
    """Store the events that are not known yet; return how many were new."""
    if not events:
        return 0
    initialize_database(database_path)
    workspace_id = workspace_id_of(database_path)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO business_events (
                event_key, event_type, workspace_id, document_id, filename, subject, page, passage,
                trigger_date, due_date, date_basis, action_kind, priority, confidence, status,
                reminder_offsets, responsible, rule_id, rule_version, flags_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    event.key,
                    event.event_type,
                    workspace_id,
                    event.document_id,
                    event.filename,
                    event.subject,
                    event.page,
                    event.passage,
                    event.trigger_date.isoformat() if event.trigger_date else None,
                    event.due_date.isoformat() if event.due_date else None,
                    event.date_basis,
                    ACTIONS[event.event_type][0],
                    event.priority,
                    round(min(max(event.confidence, 0.0), 1.0), 2),
                    TO_DO,
                    json.dumps(sorted(set(event.reminder_offsets), reverse=True)),
                    responsible,
                    event.rule_id,
                    event.rule_version,
                    json.dumps(list(dict.fromkeys(event.flags)), ensure_ascii=False),
                    now,
                    now,
                )
                for event in events
            ],
        )
        return connection.total_changes - before


def list_events(database_path: Path = DATABASE_PATH) -> list[BusinessEvent]:
    """Every event of the workspace, by due date; events without a date come last."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        # An event goes with its document, and its history with it.
        connection.execute(
            """
            DELETE FROM business_event_changes WHERE event_id IN (
                SELECT event_id FROM business_events
                WHERE document_id NOT IN (SELECT document_id FROM documents)
            )
            """
        )
        for table in ("business_events", "business_event_scans"):
            connection.execute(f"DELETE FROM {table} WHERE document_id NOT IN (SELECT document_id FROM documents)")
        rows = connection.execute(
            "SELECT * FROM business_events ORDER BY due_date IS NULL, due_date, event_id"
        ).fetchall()
    return [_record(row) for row in rows]


def get_event(event_id: int, database_path: Path = DATABASE_PATH) -> BusinessEvent | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute("SELECT * FROM business_events WHERE event_id = ?", (event_id,)).fetchone()
    return _record(row) if row else None


def event_by_key(key: str, database_path: Path = DATABASE_PATH) -> BusinessEvent | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute("SELECT * FROM business_events WHERE event_key = ?", (key,)).fetchone()
    return _record(row) if row else None


def _change(
    event_id: int,
    change: str,
    old_value: str,
    new_value: str,
    note: str,
    columns: Mapping[str, object],
    database_path: Path,
) -> None:
    assignments = ", ".join(f"{column} = ?" for column in columns)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            f"UPDATE business_events SET {assignments}, updated_at = ? WHERE event_id = ?",
            (*columns.values(), now, event_id),
        )
        connection.execute(
            """
            INSERT INTO business_event_changes (event_id, changed_at, change, old_value, new_value, note)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (event_id, now, change, old_value, new_value, note),
        )


def _saved(event_id: int, database_path: Path) -> BusinessEvent:
    event = get_event(event_id, database_path)
    if event is None:
        raise EventError(NOT_SAVED)
    return event


def _still_open(event_id: int, database_path: Path) -> BusinessEvent:
    event = _saved(event_id, database_path)
    if event.status in (DISMISSED, COMPLETED):
        raise EventError(CLOSED)
    return event


def _set_status(event_id: int, status: str, note: str, database_path: Path) -> None:
    event = _saved(event_id, database_path)
    if event.status != status:
        _change(
            event_id, "status", event.status, status, note, {"status": status, "snoozed_until": None}, database_path
        )


def complete_event(event_id: int, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Mark an event as done."""
    _set_status(event_id, COMPLETED, note, database_path)


def dismiss_event(event_id: int, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Put an event aside as not relevant. It stays stored, so it is not found again."""
    _set_status(event_id, DISMISSED, note, database_path)


def reopen_event(event_id: int, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Take back a completion, a dismissal, or a snooze."""
    _set_status(event_id, TO_DO, note, database_path)


def completions(database_path: Path = DATABASE_PATH) -> dict[int, EventChange]:
    """When each event was completed (UTC), with the note: its latest change of status to completed."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT event_id, changed_at, change, old_value, new_value, note FROM business_event_changes
            WHERE change = 'status' AND new_value = ? ORDER BY change_id
            """,
            (COMPLETED,),
        ).fetchall()
    # The latest of an event comes last and is kept.
    return {
        row["event_id"]: EventChange(row["changed_at"], row["change"], row["old_value"], row["new_value"], row["note"])
        for row in rows
    }


def complete_payment_events(
    document_ids: Collection[str], note: str = PAID_NOTE, database_path: Path = DATABASE_PATH
) -> int:
    """Complete, now, the open payment events of these documents (an invoice and its reminders); how many.

    So the time an invoice was marked paid is the time its event was
    completed, and not the time the next page that syncs the events is opened.
    """
    found = [
        event
        for event in list_events(database_path)
        if event.event_type in PAYMENT_EVENTS
        and event.document_id in document_ids
        and event.status not in (COMPLETED, DISMISSED)
    ]
    for event in found:
        complete_event(event.event_id, note, database_path)
    return len(found)


def reopen_payment_events(document_ids: Collection[str], note: str, database_path: Path = DATABASE_PATH) -> int:
    """Open again the payment events of these documents that were completed because the invoice was paid."""
    completed = completions(database_path)
    found = [
        event
        for event in list_events(database_path)
        if event.event_type in PAYMENT_EVENTS
        and event.document_id in document_ids
        and event.status == COMPLETED
        and (done := completed.get(event.event_id)) is not None
        and done.note == PAID_NOTE
    ]
    for event in found:
        reopen_event(event.event_id, note, database_path)
    return len(found)


def snooze_event(
    event_id: int,
    until: date,
    today: date | None = None,
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> None:
    """Hide an event and its reminders until a day. Its due date stays what it is."""
    event = _still_open(event_id, database_path)
    if until <= (today or date.today()):
        raise EventError(SNOOZE_IN_PAST)
    old = event.snoozed_until.isoformat() if event.snoozed_until else ""
    columns = {"status": SNOOZED, "snoozed_until": until.isoformat()}
    _change(event_id, "snoozed_until", old, until.isoformat(), note, columns, database_path)


def reschedule_event(event_id: int, due_date: date, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Set the due date as a person decided; the date found before is kept in the history."""
    event = _still_open(event_id, database_path)
    old = event.due_date.isoformat() if event.due_date else ""
    if old == due_date.isoformat():
        return
    columns = {"due_date": due_date.isoformat(), "date_basis": SET_BY_USER}
    _change(event_id, "due_date", old, due_date.isoformat(), note, columns, database_path)


def set_reminders(
    event_id: int,
    offsets: list[int],
    responsible: str | None = None,
    database_path: Path = DATABASE_PATH,
) -> None:
    """Set the days before the due date on which a reminder starts, and who is responsible."""
    event = _saved(event_id, database_path)
    chosen = sorted(set(offsets), reverse=True)
    if any(offset not in REMINDER_OFFSET_OPTIONS for offset in chosen):
        raise EventError(BAD_OFFSETS)
    if tuple(chosen) != event.reminder_offsets:
        old = ", ".join(str(offset) for offset in event.reminder_offsets)
        new = ", ".join(str(offset) for offset in chosen)
        _change(event_id, "reminder_offsets", old, new, "", {"reminder_offsets": json.dumps(chosen)}, database_path)
    if responsible is not None and " ".join(responsible.split()) != event.responsible:
        name = " ".join(responsible.split())[:120]
        _change(event_id, "responsible", event.responsible, name, "", {"responsible": name}, database_path)


def follow_source(
    event_id: int,
    due_date: date | None = None,
    priority: str | None = None,
    completed_note: str = "",
    database_path: Path = DATABASE_PATH,
    source: NewEvent | None = None,
) -> None:
    """Bring an event in line with the document it comes from.

    Used by the detection when the source changed: an invoice whose due
    date a person corrected, a reminder that arrived, an invoice a person
    marked as paid. A due date a person set on the event itself, and an
    event a person closed, are left alone. With a source, a new due date
    also takes the document and line it is stated in (a reminder's).
    """
    event = _saved(event_id, database_path)
    if event.status in (DISMISSED, COMPLETED):
        return
    if source is not None and source.subject != event.subject:
        # The amount still to pay changes with a payment or a reminder; it is not a change a person made.
        with closing(_connect(database_path)) as connection, connection:
            connection.execute(
                "UPDATE business_events SET subject = ? WHERE event_id = ?", (source.subject, event_id)
            )
    if completed_note:
        _change(
            event_id, "status", event.status, COMPLETED, completed_note,
            {"status": COMPLETED, "snoozed_until": None}, database_path,
        )  # fmt: skip
        return
    if due_date is not None and event.date_basis != SET_BY_USER and due_date != event.due_date:
        old = event.due_date.isoformat() if event.due_date else ""
        columns: dict[str, object] = {"due_date": due_date.isoformat()}
        if source is not None and source.due_date == due_date:
            columns |= {
                "document_id": source.document_id,
                "filename": source.filename,
                "page": source.page,
                "passage": source.passage,
                "date_basis": source.date_basis,
            }
        _change(event_id, "due_date", old, due_date.isoformat(), "", columns, database_path)
    if priority is not None and priority != event.priority:
        _change(event_id, "priority", event.priority, priority, "", {"priority": priority}, database_path)


def event_history(event_id: int, database_path: Path = DATABASE_PATH) -> list[EventChange]:
    """What was done with an event, the latest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT changed_at, change, old_value, new_value, note FROM business_event_changes
            WHERE event_id = ? ORDER BY change_id DESC
            """,
            (event_id,),
        ).fetchall()
    return [EventChange(row[0], row[1], row[2], row[3], row[4]) for row in rows]


def scanned_documents(database_path: Path = DATABASE_PATH) -> set[str]:
    """The documents that were looked through for events."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        return {row[0] for row in connection.execute("SELECT document_id FROM business_event_scans")}


def mark_scanned(document_id: str, database_path: Path = DATABASE_PATH) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "INSERT OR IGNORE INTO business_event_scans (document_id, scanned_at) VALUES (?, ?)",
            (document_id, _now()),
        )


def as_calendar_events(events: list[BusinessEvent], today: date, title_of) -> list[CalendarEvent]:
    """Events with a date as the calendar's own entries, for its month view and its calendar file.

    Dismissed and snoozed events are left out; completed ones are shown
    as done. title_of gives the text of an entry in the user's language.
    """
    entries = []
    for event in events:
        status = event.status_on(today)
        if event.due_date is None or status in (DISMISSED, SNOOZED):
            continue
        offsets = sorted(event.reminder_offsets, reverse=True) or [1]
        entries.append(
            CalendarEvent(
                event_id=event.event_id,
                document_id=event.document_id,
                filename=event.filename,
                due_date=event.due_date,
                title=title_of(event),
                page=event.page,
                remind_days_before=offsets[0],
                done=status == COMPLETED,
                extra_reminder_days=tuple(offsets[1:]),
                uid=f"hauskompass-business-{event.workspace_id}-{event.event_id}@localhost",
            )
        )
    return entries


@dataclass(frozen=True)
class TimelineEntry:
    day: date
    # Days before the due date the reminder starts; 0 is the due date itself.
    offset: int
    event: BusinessEvent


def reminder_timeline(events: list[BusinessEvent], today: date) -> list[TimelineEntry]:
    """Every reminder day and due date from today on, of events still to do, in order."""
    entries = [
        TimelineEntry(event.due_date - timedelta(days=offset), offset, event)
        for event in events
        if event.due_date is not None and event.status_on(today) == TO_DO
        for offset in {0, *event.reminder_offsets}
    ]
    upcoming = [entry for entry in entries if entry.day >= today]
    return sorted(upcoming, key=lambda entry: (entry.day, -entry.offset, entry.event.event_id))
