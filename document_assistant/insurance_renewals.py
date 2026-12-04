"""The next renewal dates of the insurance policies in the saved letters.

An insurance renews for another year unless it is cancelled, so its
cancellation deadline, the end of its period, and its renewal come back
every year (see due_dates.py). A date the letter shows for an earlier year
is moved to its next yearly date; a date still ahead is taken as written.
Nothing here calls a model.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from document_assistant.document_extraction import load_extraction
from document_assistant.document_store import DATABASE_PATH, list_documents, list_saved_extractions
from document_assistant.due_dates import next_yearly_dates, repeats_yearly
from document_assistant.insurance_review import reference_key


@dataclass(frozen=True)
class Renewal:
    # The saved letter the date comes from.
    document_id: str
    filename: str
    page: int | None
    insurance_type: str
    # What is due, as the extraction wrote it, in English.
    description: str
    due_date: date
    # The date in the letter, when it is from an earlier year.
    letter_shows: date | None = None

    def days_until(self, today: date) -> int:
        return (self.due_date - today).days


def upcoming_renewals(today: date, database_path: Path = DATABASE_PATH) -> list[Renewal]:
    """The yearly dates of every saved insurance letter from today on, soonest first.

    Letters about one policy share a reference number. When several of them
    lead to the same date, only the letter saved last is named.
    """
    saved_at = {document.document_id: document.saved_at for document in list_documents(database_path)}
    newest: dict[tuple[str, date], tuple[str, Renewal]] = {}
    for document_id, filename, extraction_json in list_saved_extractions(database_path):
        extraction = load_extraction(extraction_json)
        if extraction.document_type != "insurance":
            continue
        moved = next_yearly_dates(extraction, today)
        policy = reference_key(extraction.reference_number) or document_id
        for due in extraction.due_dates:
            if not repeats_yearly(extraction.document_type, due.description):
                continue
            try:
                written = date.fromisoformat(due.date)
            except ValueError:
                continue
            renewal = Renewal(
                document_id,
                filename,
                due.page or None,
                getattr(extraction, "insurance_type", None) or "",
                due.description,
                moved.get(due.date, written),
                written if due.date in moved else None,
            )
            saved = saved_at.get(document_id, "")
            known = newest.get((policy, renewal.due_date))
            if known is None or saved > known[0]:
                newest[(policy, renewal.due_date)] = (saved, renewal)
    return sorted(
        (renewal for _, renewal in newest.values()),
        key=lambda renewal: (renewal.due_date, renewal.filename),
    )
