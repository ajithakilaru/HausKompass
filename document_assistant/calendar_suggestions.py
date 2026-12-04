"""Calendar entries the chat model suggests.

The model never writes to the calendar: the chat shows its suggestion with
a button, and only the user's click adds the entry.
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from document_assistant.calendar_store import list_calendar_events
from document_assistant.chat_records import CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME, CurrentDocument
from document_assistant.document_store import (
    DATABASE_PATH,
    list_documents,
)

# The one tool that prepares an action. It never writes: the chat shows its
# suggestion with a button, and only the user's click adds the entry.
CALENDAR_SUGGESTION_TOOL = "suggest_calendar_entry"


@dataclass(frozen=True)
class CalendarSuggestion:
    """A calendar entry the model suggested; the user decides whether to add it."""

    due_date: date
    title: str
    # A filename, or CHAT_DOCUMENT_NAME when it belongs to no document.
    document: str
    page: int | None
    remind_days_before: int


def find_calendar_document(
    name: str,
    current_document: CurrentDocument | None,
    database_path: Path = DATABASE_PATH,
) -> tuple[str, str] | None:
    """The (document_id, filename) a suggested entry belongs to.

    Without a name it is the document open in the chat, or no document.
    Returns None when a name is given and no document has it.
    """
    wanted = name.strip().lower()
    if current_document is not None and wanted in (
        "",
        current_document.filename.lower(),
    ):
        return current_document.document_id, current_document.filename
    if wanted in ("", CHAT_DOCUMENT_NAME.lower()):
        return CHAT_DOCUMENT_ID, CHAT_DOCUMENT_NAME
    for document in list_documents(database_path):
        if document.filename.lower() == wanted:
            return document.document_id, document.filename
    return None


def suggestion_in_calendar(
    document_id: str,
    suggestion: CalendarSuggestion,
    database_path: Path = DATABASE_PATH,
) -> bool:
    """Whether the calendar already holds this deadline.

    For a document, an entry on the same date counts, because the model may
    word the title differently from the entry the user added.
    """
    return any(
        event.due_date == suggestion.due_date and (document_id != CHAT_DOCUMENT_ID or event.title == suggestion.title)
        for event in list_calendar_events(database_path, document_id=document_id)
    )


def parse_calendar_suggestion(result: str) -> CalendarSuggestion | None:
    """Read a suggest_calendar_entry result; None if it suggests nothing."""
    try:
        data = json.loads(result)
        return CalendarSuggestion(
            due_date=date.fromisoformat(data["date"]),
            title=str(data["title"]),
            document=str(data["document"]),
            page=int(data["page"]) if data.get("page") else None,
            remind_days_before=int(data["remind_days_before"]),
        )
    except (ValueError, KeyError, TypeError):
        return None
